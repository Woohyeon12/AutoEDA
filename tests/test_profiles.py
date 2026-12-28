import json
from datetime import date, datetime, time
from pathlib import Path
from typing import Any

import polars as pl
import pytest
from PIL import Image
from sklearn.metrics import f1_score

from autoeda.profiling import profile
from autoeda.quality import assess, missing_mask
from autoeda.routing import SEMANTICS, train_model


def test_held_out_semantic_macro_f1() -> None:
    # Hand-labelled columns come from different domains than the generated training data.
    examples: dict[str, dict[str, list[Any]]] = {
        "continuous": {"voltage": ["-0.002", "2e3", "0.0"], "질량": ["54.23", "29.9", "64.05"]},
        "discrete": {"samples": ["1", "3", "10"], "빈도": ["1,100", "200", "0"]},
        "boolean": {"deployed": ["No", "YES", "NO"], "확인": ["True", "false", "True"]},
        "empty": {"obsolete": [None, " N/A ", " "], "철회일": ["None", "", "NULL"]},
        "identifier": {
            "송장": ["00452", "04242", "05739"],
            "receiver": ["010-9876-2345", "01023456789", None],
            "lot": ["Z443", "Z876", "Z885"],
            "order_id": ["20251111", "20251112", "20251114"],
        },
        "categorical": {"finish": ["matte", "gloss", "matte"], "직업": ["회사원", "공무원", "연구원"]},
        "ordinal": {"priority": ["Medium", "High", "Low"], "난이도": ["하", "상", "중"]},
        "normalized": {"city": ["Jeju", "JEJU", "Busan"], "지역": ["울산", "광주", " 울산"]},
        "text": {
            "사유": [
                "건전지가 들어 있지 않아 환불했습니다",
                "처음부터 전원이 안 켜집니다",
                "설명서와 다릅니다",
            ],
            "memo": ["The latch broke on delivery", "Keep away from light", "No issue found"],
        },
        "datetime": {
            "납기": ["20240229", "2024-03-01", "2024/05/05"],
            "created": ["2025-09-23T09:00:00Z", "2025-11-30", None],
        },
        "time": {"clock": ["10:10", "18:45:32", "03:00"], "입장": ["9:00", "23:55", None]},
        "currency": {"합계": ["15,000원", "₩1,000", "90원"], "pay": ["USD 20", "$3.25", "3 USD"]},
        "percent": {"진행": ["95%", "50%", "0%"], "yield": ["22.4%", "0 %", "98.8%"]},
        "latitude": {"station_lat": ["34.2", "33", "35.1"], "위도": ["-80", "89", "12"]},
        "longitude": {"경도": ["127.5", "128.1", "129.1"], "lon": ["-101", "-110", "-115"]},
        "url": {"link": ["https://example.org/a.jpg", "https://example.net/b", None]},
        "email": {"sender": ["a@b.test", "b@c.test", None]},
        "json": {"metrics": ['{"rpm":1500}', '{"speed":20.3}', "{}"]},
        "list": {"tags": ['["b", "x"]', "[]", '["outdoor"]']},
        "image": {"scan": ["img/A.JPG", "front.bmp", "img/녹색.webp"]},
        "mixed": {"result": ["실패", "33", "1.4"], "elements": ["[1]", '{"v":1}', "etc"]},
        "unknown": {"blob": [b"\x00", b"\x99", b"\x01"]},
    }
    truth = {name: label for label, columns in examples.items() for name in columns}
    df = pl.DataFrame(
        {name: values for columns in examples.values() for name, values in columns.items()}
    )
    clean, p = profile(df)
    assert clean.shape == df.shape and clean.columns == df.columns
    assert set(truth.values()) == set(SEMANTICS)
    score = f1_score(list(truth.values()), [p[name].semantic for name in truth], average="macro")
    print(f"{len(truth)} columns, {len(examples)} classes, macro F1 {score:.4f}")
    assert score >= 0.95, {k: (v, p[k].semantic) for k, v in truth.items() if v != p[k].semantic}


def test_clean_copy_dates_numeric_and_features() -> None:
    df = pl.DataFrame(
        {
            "when": [
                "2024년 2월 29일",
                "2023-02-29",
                "2026-10-02T01:02:03+09:00",
                "2026.8.3",
                "20260705123343",
            ],
            "ratio": ["50%", " 45.5% ", "-3%", "101%", "3%"],
            "market_share_pct": ["50%", " 45.5% ", "-3%", "101%", "3%"],
            "pay": ["₩9,000", "1,500원", "301원", "10원", "1,2원"],
            "clock": ["09:30", "13:37:01", "01:02:03.45", "25:10", "6:30"],
            "x": ["1", "2", "3", "4", "950000"],
        }
    )
    original = df.clone()
    clean, p = profile(df)
    assert df.equals(original)
    assert clean["when"].to_list() == [
        datetime(2024, 2, 29),
        None,
        datetime(2026, 10, 1, 16, 2, 3),
        datetime(2026, 8, 3),
        datetime(2026, 7, 5, 12, 33, 43),
    ]
    assert clean["ratio"].to_list() == [50, 45.5, -3, 101, 3] and p["ratio"].invalid == 0
    assert clean["market_share_pct"].to_list() == [50, 45.5, None, None, 3]
    assert p["market_share_pct"].range_invalid == p["market_share_pct"].invalid == 2
    assert clean["pay"].to_list() == [9000, 1500, 301, 10, None]
    assert clean["clock"][0] == datetime(1970, 1, 1, 9, 30) and p["clock"].invalid == 1
    assert p["x"].features["outlier_ratio"] == 0.2
    assert p["x"].features["monotonic_ratio"] == 1
    assert p["x"].features["entropy"] == pytest.approx(2.321928)
    issues = {i["code"] for i in assess(df, clean, p)["issues"]}
    assert {"invalid_date", "invalid_range", "type_mismatch"} <= issues


def test_model_feedback_thresholds_and_overrides() -> None:
    df = pl.DataFrame({"department": ["QA", "IT", "HR", "QA"]})
    _, p = profile(df)
    a = p["department"]
    assert "로지스틱" in a.reason and sum(a.candidates.values()) == pytest.approx(1)
    model = train_model([(a.features, "ordinal")])
    _, trained = profile(df, model=model)
    assert trained["department"].candidates["ordinal"] > 0
    _, uncertain = profile(df, thresholds=(1, 1, 1))
    assert uncertain["department"].semantic == "unknown"
    clean, forced = profile(df, overrides={"department": "continuous"})
    assert clean["department"].null_count() == 4 and forced["department"].invalid == 4
    with pytest.raises(ValueError):
        train_model([({}, "bogus")])
    for args in (
        {"overrides": {"department": "bogus"}},
        {"sample_size": 0},
        {"thresholds": (0.1, 0.5, 0.7)},
    ):
        with pytest.raises(ValueError):
            profile(df, **args)


def test_quality_missing_duplicate_and_weights() -> None:
    raw = pl.DataFrame(
        {"a": [None, "", "  ", "Null", "-", "5", "5"], "b": [None, "", "  ", "N/A", "None", "ok", "ok"]}
    )
    clean, p = profile(raw)
    q = assess(raw, clean, p)
    assert q["missing"]["a"] == {
        "null": 1,
        "empty": 1,
        "whitespace": 1,
        "placeholder": 2,
        "empty_list": 0,
    }
    assert q["missing_by_row"] == [{"count": 0, "rows": 2}, {"count": 2, "rows": 5}]
    assert q["missing_patterns"] == [{"columns": ["a", "b"], "rows": 5}]
    assert q["missing_corr"]["a"]["b"] == pytest.approx(1.0)
    assert missing_mask(raw).sum().row(0) == (5, 5)
    assert q["duplicates"] == 1 and p["a"].missing == 5
    assert q["components"]["integrity"] is None
    assert q["weights"]["completeness"] == pytest.approx(30 / 85)
    assert q["score"] == pytest.approx((30 * 200 / 7 + 25 * 100 + 15 * 600 / 7 + 15 * 100) / 85)
    json.dumps(q, allow_nan=False)
    assert assess(raw, clean, p, integrity=60)["weights"]["integrity"] == pytest.approx(0.15)
    with pytest.raises(ValueError):
        assess(raw, clean, p, integrity=101)
    with pytest.raises(ValueError):
        assess(raw, clean, p, weights={"validity": -1})
    with pytest.raises(ValueError):
        assess(raw, clean.head(1), p)


def test_file_scope_quality_and_schema(tmp_path: Path) -> None:
    Image.new("RGB", (1, 1)).save(tmp_path / "a.png")
    df = pl.DataFrame(
        {
            "count": ["a.png", "../a.png", "missing.jpg", "a.png"],
            "id": ["001", "002", "001", "003"],
            "region": ["abc", "AbC", "�", "ＡBC"],
        }
    )
    clean, p = profile(df, image_root=tmp_path)
    q = assess(df, clean, p, baseline={"id": "identifier", "old": "text"}, integrity=69)
    issues = {i["code"]: i["count"] for i in q["issues"]}
    assert issues["missing_file"] == issues["notation"] == 2
    assert {"duplicate_key", "encoding_error", "broken_reference", "schema_drift"} <= issues.keys()
    assert clean["region"].to_list() == df["region"].to_list()


def test_native_types_extremes_empty_sampling() -> None:
    frame = pl.DataFrame(
        {
            "age": [20, 21, 22],
            "flag": [True, False, None],
            "x": [float("inf"), float("nan"), -0.4],
            "start": [time(9, 45)] * 3,
            "day": [date(2026, 1, 3)] * 3,
            "items": [[1, 2], [3], []],
        }
    )
    clean, p = profile(frame)
    assert clean["x"].to_list() == [None, None, -0.4]
    assert p["x"].missing == p["x"].invalid == 1 and p["age"].physical == "Integer"
    assert p["items"].semantic == "list" and p["start"].semantic == "time"
    assert clean["flag"].to_list() == [True, False, None]
    assert p["day"].physical == "DateTime"
    empty = frame.head(0)
    assert assess(empty, *profile(empty))["score"] is None
    blank = pl.DataFrame({"column": [None] * 4})
    assert assess(blank, *profile(blank))["components"]["completeness"] == 0
    raw = pl.DataFrame({"x": ["2"] * 99 + ["0001"], "category": [f"stage {i}" for i in range(100)]})
    typed, columns = profile(raw, sample_size=3)
    assert typed["x"][-1] == "0001" and columns["category"].unique == 100
    assert {"near_constant", "high_cardinality"} <= {
        r["code"] for r in assess(raw, typed, columns)["issues"]
    }
