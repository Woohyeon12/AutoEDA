"""Run from autoeda with PYTHONPATH=src. Inputs are generated entirely in memory."""

import gc
import json
import platform
from importlib.metadata import version
from pathlib import Path
from time import perf_counter
from typing import Any

import numpy as np
import polars as pl
import psutil
from scipy import stats
from sklearn.metrics import f1_score

from autoeda.loaders import read_csv
from autoeda.quality.missing import missing_codes
from autoeda.services.pipeline import run
from autoeda.settings import Settings, configure
from autoeda.statistics import describe

GOALS = {10000: 2, 100000: 5, 1000000: 30}


def _measure(n: int, config: Settings) -> dict[str, Any]:
    rng = np.random.default_rng(73)
    values: dict[str, Any] = {f"sensor_{j}": rng.normal(12, 3, n).round(3) for j in range(12)}
    values.update({f"count_{j}": rng.integers(1, 501, n) for j in range(4)})
    values["category"] = rng.choice(["fabric", "wood", "ceramic", "steel"], n)
    values["region"] = rng.choice(["서울", "제주", "대전", "울산"], n)
    values["active"] = rng.choice(["true", "false"], n)
    values["date"] = rng.choice(["2026-01-05", "2026-02-17", "2026-03-11"], n)
    df = pl.DataFrame(values)
    for s in df.columns[:4]:
        df = df.with_columns(df[s].set(pl.Series(rng.random(n) < 0.02), None))
    csv_bytes = df.write_csv().encode("utf-8")
    del df, values
    gc.collect()
    start = perf_counter()
    source = read_csv(csv_bytes, config)
    parsed = perf_counter()
    table = run({"data": source}, config)["data"]
    end = perf_counter()
    assert table.raw.shape == (n, 20) and len(table.results) == 20 and table.quality
    assert all("mean" in table.results[f"sensor_{i}"].metrics for i in range(12))
    return {
        "rows": n,
        "columns": 20,
        "bytes": len(csv_bytes),
        "parse_seconds": round(parsed - start, 4),
        "analysis_seconds": round(end - parsed, 4),
        "total_seconds": round(end - start, 4),
        "goal_seconds": GOALS.get(n),
        "meets_goal": end - start <= GOALS.get(n, 0),
    }


def _quality(config: Settings) -> dict[str, Any]:
    # Independent hand-labeled examples, including names without semantic hints.
    fixture: dict[str, tuple[str, list[Any]]] = {
        "무게": ("continuous", ["0.86", "3.11", "2.93", "1.08", None, "1.99"]),
        "재고": ("discrete", ["11", "0", "4", None, "17", "21"]),
        "소재": ("categorical", ["나무", "알루미늄", "나무", "유리", "알루미늄", "유리"]),
        "priority": ("ordinal", ["medium", "low", "low", "high", "medium", None]),
        "도시": ("normalized", ["인천", "춘천", "춘천", "인천", "목포", "인천"]),
        "메모": (
            "text",
            [
                "작은 흠집이 있어 교체가 필요함",
                "정상 출고했습니다",
                "원산지 표기 다시 확인해주세요",
                "담당자가 오늘 회수 예정",
                "배송이 조금 늦어졌어요",
                None,
            ],
        ),
        "일련번호": ("identifier", ["00371", "00372", "00373", "00374", "00375", None]),
        "납품": (
            "datetime",
            ["2025-07-31", "2025-08-01", "2025-08-01", "2025-08-02", None, "2025-08-05"],
        ),
        "출발": ("time", ["07:20", "16:44", "09:21", "12:30", "18:15", "06:10"]),
        "사진": ("image", [f"assets/item-{i}.jpeg" for i in range(6)]),
        "위도": ("latitude", ["35.138", "36.745", "35.012", "37.124", "35.16", "33.52"]),
        "경도": ("longitude", ["127.918", "129.14", "126.245", "127.01", "128.2", "129.41"]),
        "운임": ("currency", ["₩300", "₩850", "₩300", "₩1100", None, "₩910"]),
        "공제율": ("percent", ["5%", "0%", "10%", None, "10%", "3.5%"]),
        "웹사이트": ("url", [f"https://example.org/v/{i}" for i in range(6)]),
        "담당": ("email", [f"item-{i}@example.org" for i in range(6)]),
        "포장": ("json", [json.dumps({"pieces": i}) for i in range(6)]),
        "치수": ("list", [json.dumps([i, 22]) for i in range(6)]),
        "검사": ("mixed", ["6.7", "검토", "보류", None, "2.8", "7.3"]),
        "입고": ("boolean", ["TRUE", "FALSE", "TRUE", "TRUE", None, "FALSE"]),
        "후속": ("empty", [None] * 6),
    }
    frame = pl.DataFrame({key: values for key, (_, values) in fixture.items()})
    table = run({"data": read_csv(frame.write_csv().encode("utf-8"), config)}, config)["data"]
    labels = [kind for kind, _ in fixture.values()]
    types = [table.types[key] for key in fixture]
    f1 = float(f1_score(labels, types, average="macro", zero_division=0))
    missing = int(sum(col.null_count() for col in frame))
    found = int(
        sum(((missing_codes(table.raw[key]) == 1) & frame[key].is_null()).sum() for key in fixture)
    )
    sample = np.random.default_rng(17).normal(size=1234)
    report = describe(pl.Series(sample))
    summary = stats.describe(sample, bias=False)
    ref = {
        "mean": summary.mean,
        "variance": summary.variance,
        "skewness": summary.skewness,
        "kurtosis": summary.kurtosis,
        "q1": np.percentile(sample, 25),
        "q3": np.percentile(sample, 75),
        "median": np.median(sample),
        "std": np.std(sample, ddof=1),
    }
    errors = {key: float(abs(report[key] - expected)) for key, expected in ref.items()}
    assert missing > 0 and max(errors.values()) < 1e-10
    return {
        "labeled_columns": len(fixture),
        "macro_f1": round(f1, 6),
        "macro_f1_goal": 0.95,
        "misclassified": {
            key: {"expected": label, "actual": table.types[key]}
            for key, (label, _) in fixture.items()
            if table.types[key] != label
        },
        "explicit_nulls": missing,
        "explicit_nulls_found": found,
        "explicit_null_recall": found / missing,
        "explicit_null_recall_goal": 1.0,
        "absolute_error_vs_scipy_numpy": errors,
        "error_tolerance": 1e-10,
    }


if __name__ == "__main__":
    config = configure()
    _measure(1000, config)
    result: dict[str, Any] = {
        "environment": {
            "system": platform.system(),
            "release": platform.release(),
            "machine": platform.machine(),
            "logical_cpus": psutil.cpu_count(),
            "ram_gib": round(psutil.virtual_memory().total / 2**30, 1),
            "python": platform.python_version(),
            "packages": {
                p: version(p) for p in ("numpy", "scipy", "scikit-learn", "polars", "statsmodels")
            },
        },
        "notes": [
            "합성 CSV 20열(연속형 12, 이산형 4, 범주·지역·참거짓·날짜 각 1). 앞 4개 열은 약 2% 결측.",
            "1,000행 예열 후 크기별 1회 측정. 메모리 내 CSV 읽기부터 기본 분석·품질 평가까지 포함.",
            "파일 생성·디스크 읽기·화면 렌더링·이미지 추론·추가 통계 검정 제외. 캐시 및 사용자 학습 이력 미사용.",
            "분류 검증은 수작업으로 작성한 소형 예시이며 실데이터의 정확도나 처리 시간을 보장하지 않음.",
        ],
        "quality": _quality(config),
        "timings": [],
    }
    for n in GOALS:
        timing = _measure(n, config)
        print(timing, flush=True)
        result["timings"].append(timing)
    Path(__file__).with_name("latest.json").write_text(
        json.dumps(result, ensure_ascii=False, allow_nan=False, indent=2) + "\n", encoding="utf-8"
    )
