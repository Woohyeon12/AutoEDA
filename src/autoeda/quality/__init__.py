"""Quality diagnostics are independent of chart and analysis selection."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Any

import numpy as np
import polars as pl

from ..domain import NUMERIC
from .missing import KINDS, missing_codes, missing_mask, strings

if TYPE_CHECKING:
    from ..profiling import ColumnProfile

__all__ = ["assess", "missing_mask"]
DEFAULT_WEIGHTS = {
    "completeness": 0.30,
    "validity": 0.25,
    "uniqueness": 0.15,
    "consistency": 0.15,
    "integrity": 0.15,
}
GROUPS = {"normalized", "ordinal", "categorical"}
CHECKED = NUMERIC | {"boolean", "datetime", "time", "url", "email", "list", "json", "image"}


def _missing(raw: pl.DataFrame, profiles: dict[str, ColumnProfile]) -> dict[str, Any]:
    breakdown = {}
    masks = []
    for name, p in profiles.items():
        codes = missing_codes(strings(raw[name]), literal=p.literal)
        counts = np.bincount(codes.to_numpy(), minlength=len(KINDS) + 1)
        if raw.height - counts[0] != p.missing:
            raise ValueError(f"{name} 원본과 열 프로필의 결측 수가 다릅니다.")
        breakdown[name] = dict(zip(KINDS, counts[1:].tolist()))
        if p.missing:
            masks.append(codes > 0)
    by_row = []
    patterns = []
    corr: dict[str, dict[str, float]] = {}
    if masks:
        data = pl.DataFrame([m.alias(str(i)) for i, m in enumerate(masks)])
        histogram = np.bincount(data.sum_horizontal().to_numpy())
        by_row = [{"count": i, "rows": int(rows)} for i, rows in enumerate(histogram) if rows]
        groups = (
            data.filter(pl.any_horizontal(pl.all()))
            .group_by(pl.all())
            .len()
            .sort(["len", *data.columns], descending=[True, *([False] * data.width)])
        )
        for *mask, rows in groups.head(20).iter_rows():
            patterns.append(
                {"columns": [s.name for s, absent in zip(masks, mask) if absent], "rows": rows}
            )
        varying = [s for s in masks if profiles[s.name].missing < raw.height]
        # shortcut: cap the quadratic heatmap at 100 columns, paginate for wider tables.
        if varying:
            block = pl.DataFrame(varying[:100])
            matrix = np.atleast_2d(np.corrcoef(block.to_numpy().T))
            corr = {
                name: dict(zip(block.columns, row.tolist())) for name, row in zip(block.columns, matrix)
            }
    elif raw.height:
        by_row = [{"count": 0, "rows": raw.height}]
    return {
        "missing": breakdown,
        "missing_by_row": by_row,
        "missing_patterns": patterns,
        "missing_corr": corr,
        "missing_corr_truncated": len(corr) == 100 and len(masks) > 100,
    }


def _variants(present: pl.Series) -> int:
    normalized = present.str.normalize("NFKC").str.strip_chars().str.to_lowercase()
    counts = pl.DataFrame({"label": normalized, "value": present}).group_by("label", "value").len()
    typical = counts.group_by("label").agg(pl.col("len").max())
    return len(present) - int(typical["len"].sum())


def assess(
    raw: pl.DataFrame,
    clean: pl.DataFrame,
    profiles: dict[str, ColumnProfile],
    *,
    integrity: float | None = None,
    integrity_violations: int | None = None,
    weights: dict[str, float] | None = None,
    baseline: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Compute scores on applicable denominators only. Integrity is a percentage, 0–100."""
    if raw.shape != clean.shape or raw.columns != clean.columns or set(profiles) != set(raw.columns):
        raise ValueError("원본, 분석 데이터와 열 프로필이 서로 일치하지 않습니다.")
    if integrity is not None and not 0 <= integrity <= 100:
        raise ValueError("참조 무결성 점수 범위는 0~100입니다.")
    if integrity_violations is not None and (
        not isinstance(integrity_violations, int)
        or integrity_violations < 0
        or bool(integrity_violations) != (integrity is not None and integrity < 100)
    ):
        raise ValueError("참조 무결성 점수와 위반 건수가 일치하지 않습니다.")
    configured = DEFAULT_WEIGHTS | (weights or {})
    if configured.keys() != DEFAULT_WEIGHTS.keys() or any(
        not math.isfinite(w) or w < 0 for w in configured.values()
    ):
        raise ValueError("등록된 품질 항목과 0 이상의 유한한 가중치를 사용하세요.")
    issues = []

    def report(name: str, code: str, count: int, detail: str) -> None:
        if count:
            if code in {"invalid_date", "type_mismatch", "invalid_range", "missing_file"}:
                status = "분석에서 제외"
            elif code == "missing":
                status = "결측"
            else:
                status = "원본 검토"
            issues.append(
                {"column": name, "status": status, "code": code, "count": count, "detail": detail}
            )

    rows = raw.height
    cells = rows * raw.width
    duplicates = rows - raw.n_unique() if cells else 0
    report("전체", "duplicate_row", duplicates, "첫 행을 제외한 원본 중복 행")
    missing = checked = invalid = comparable = inconsistent = 0
    for name, p in profiles.items():
        kind = p.semantic
        n = rows - p.missing
        if (
            p.name != name
            or not 0 <= p.missing <= rows
            or not 0 <= p.unique <= n
            or min(p.range_invalid, p.missing_files) < 0
            or p.range_invalid + p.missing_files > p.invalid
            or p.missing + p.invalid != clean[name].null_count()
        ):
            raise ValueError(f"{name} 분석 데이터와 열 프로필의 집계가 일치하지 않습니다.")
        missing += p.missing
        report(
            name,
            "missing",
            p.missing,
            "NULL·빈 문자열·공백" + ("" if p.literal else "·대체 표기·값이 없는 목록"),
        )
        if kind in CHECKED:
            invalid += p.invalid
            checked += n
        if kind in {"datetime", "time"}:
            report(name, "invalid_date", p.invalid, "존재하지 않거나 해석할 수 없는 날짜·시각")
        else:
            report(
                name, "type_mismatch", p.invalid - p.range_invalid - p.missing_files, "예상 형식 불일치"
            )
        report(
            name,
            "invalid_range",
            p.range_invalid,
            "범위 초과 후보 (위도 ±90, 경도 ±180, 점유율·확률 등 0~100%)",
        )
        report(name, "missing_file", p.missing_files, "지정 폴더 내 파일 누락 또는 허용되지 않은 경로")
        if p.features.get("currency_units", 0) > 1:
            report(name, "mixed_currency", n, p.reason)
        elif kind == "mixed":
            report(name, "mixed", n, "여러 형식의 값이 섞여 있습니다.")
        if kind == "identifier":
            report(
                name, "duplicate_key", n - p.unique, "식별자 중복 후보입니다. 외래키 여부를 확인하세요."
            )
        if kind in GROUPS and n >= 20 and p.unique / n >= 0.9:
            report(name, "high_cardinality", p.unique, "고유값 비율 90% 이상")
        valid = n - p.invalid
        if valid and p.unique == 1:
            report(name, "constant", valid, "유효한 값이 한 종류입니다.")
        elif valid >= 20 and p.unique <= valid * 0.05 + 1:
            counts = clean[name].drop_nulls().alias("value").value_counts()
            maximum = counts["count"].to_numpy().max(initial=0).item()
            if maximum / valid >= 0.95:
                report(name, "near_constant", maximum, "하나의 값이 95% 이상을 차지합니다.")
        damaged = 0
        if raw[name].dtype == pl.String:
            damaged = int(raw[name].str.contains("\ufffd", literal=True).sum())
            report(name, "encoding_error", damaged, "문자 변환 중 대체된 문자(�)가 있습니다.")
        if kind in GROUPS or kind == "text":
            comparable += n
            present = clean[name].drop_nulls()
            if damaged:
                present = present.filter(~present.str.contains("\ufffd", literal=True))
            variants = _variants(present) if kind in GROUPS and len(present) else 0
            inconsistent += variants + damaged
            report(name, "notation", variants, "공백·대소문자·유니코드 정규화 후 일치하는 다른 표기")
    if baseline is not None:
        for name in sorted(baseline.keys() | profiles.keys()):
            previous = baseline.get(name, "없음")
            current = profiles[name].semantic if name in profiles else "없음"
            if previous != current:
                report(name, "schema_drift", 1, f"이전 유형 {previous} → 현재 유형 {current}")
    if integrity is not None and integrity < 100:
        detail = f"참조 무결성 점수가 {integrity:.2f}%입니다."
        if integrity_violations is None:
            detail += " 표 단위 경고이며 위반 건수는 제공되지 않았습니다."
        report("전체", "broken_reference", integrity_violations or 1, detail)

    def score(errors: int, total: int) -> float | None:
        return 100 * (total - errors) / total if total else None

    components = {
        "completeness": score(missing, cells),
        "validity": score(invalid, checked),
        "uniqueness": score(duplicates, rows),
        "consistency": score(inconsistent, comparable),
        "integrity": integrity,
    }
    total_weight = sum(configured[k] for k, v in components.items() if v is not None)
    effective = {
        k: configured[k] / total_weight if total_weight and v is not None else 0.0
        for k, v in components.items()
    }
    overall = sum(effective[k] * v for k, v in components.items() if v is not None)
    formulas = {
        "completeness": f"전체 셀 {cells:,}개 중 결측 {missing:,}개 제외 비율",
        "validity": f"형식·범위 검사 대상 비결측값 {checked:,}개 중 오류 {invalid:,}개 제외 비율",
        "uniqueness": f"원본 {rows:,}행 중 중복 {duplicates:,}행 제외 비율",
        "consistency": f"범주·텍스트 {comparable:,}개 중 표기 충돌·문자 깨짐 {inconsistent:,}개 제외 비율",
        "integrity": "관계 검사에서 제공한 참조키 일치율",
    }
    return {
        "score": round(overall, 4) if total_weight else None,
        "components": components,
        "weights": effective,
        "formulas": formulas,
        "duplicates": duplicates,
        "issues": issues,
        **_missing(raw, profiles),
    }
