"""Column profiling and typed analysis copies. Never modify the source."""

import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import polars as pl
from sklearn.pipeline import Pipeline

from ..domain import NUMERIC
from ..quality.missing import missing_codes, strings
from ..routing import file_exists, route, structured
from ..routing.features import EMAIL, FALSE, GROUPED, IMAGE, MONEY, TRUE, URL, features

RANGES = {"latitude": (-90, 90), "longitude": (-180, 180)}
UNITS = {"₩": "KRW", "원": "KRW", "$": "USD", "€": "EUR", "£": "GBP", "¥": "JPY"}


def _bounded_percent(name: str) -> bool:
    # A change in a share can be negative, even when the share itself cannot.
    name = re.sub(r"(?<=[a-z])(?=[A-Z])", "_", name).lower()
    if re.search(r"change|delta|growth|diff|yoy|mom|qoq|변화|증감|성장|변동|차이", name):
        return False
    return bool(
        re.search(
            r"(?:^|[\W_])(?:share|proportion|probability|completion|progress)(?:$|[\W_])"
            r"|점유율|구성비|비중|확률|진행률|완료율",
            name,
        )
    )


def _currency_units(values: pl.Series) -> set[str]:
    markers = (
        values.str.strip_chars()
        .str.extract_all(MONEY)
        .explode(empty_as_null=False)
        .drop_nulls()
        .unique()
    )
    units = {item.strip().upper() for item in markers}
    return {UNITS.get(unit, unit) for unit in units}


@dataclass(frozen=True)
class ColumnProfile:
    name: str
    physical: str
    semantic: str
    confidence: float
    reason: str
    features: dict[str, float]
    candidates: dict[str, float]
    missing: int
    unique: int
    invalid: int
    range_invalid: int = 0
    missing_files: int = 0
    literal: bool = False


def _physical(column: pl.Series) -> str:
    dtype = column.dtype
    if dtype.is_integer():
        return "Integer"
    if dtype.is_numeric():
        return "Float"
    if dtype in (pl.Null, pl.Boolean, pl.Binary, pl.Time):
        return str(dtype)
    if dtype in (pl.Date, pl.Datetime):
        return "DateTime"
    return "String"


def _date_order(values: pl.Series) -> str | None:
    """Choose the order only if the column contains unambiguous evidence."""
    dates = values.str.strip_chars()
    day_first = dates.str.to_date("%d/%m/%Y", strict=False).is_not_null()
    month_first = dates.str.to_date("%m/%d/%Y", strict=False).is_not_null()
    dmy = (day_first & ~month_first).any()
    mdy = (month_first & ~day_first).any()
    if dmy == mdy:
        return None
    return "일/월/연도" if dmy else "월/일/연도"


def _temporal(s: pl.Series, kind: str) -> pl.Series:
    formats: tuple[str, ...]
    if kind == "time":
        s = "1970-01-01 " + s.str.replace(r"^1970-01-01[ T]", "")
        formats = ("%Y-%m-%d %H:%M:%S%.f", "%Y-%m-%d %H:%M")
    else:
        s = s.str.replace(r"^(\d{4}-\d{2})$", r"$1-01")
        s = s.str.replace(r"^(\d{4})[./년]\s*(\d{1,2})[./월]\s*(\d{1,2})일?", r"$1-$2-$3").str.replace(
            "T", " "
        )
        formats = (
            "%Y-%m-%d",
            "%Y%m%d",
            "%Y-%m-%d %H:%M:%S%.f",
            "%Y-%m-%d %H:%M",
            "%Y%m%d%H%M%S",
            "%Y-%m-%d %H:%M:%S%.f%#z",
            "%Y-%m-%d %H:%M%#z",
        )
    return (
        s.to_frame()
        .select(
            pl.coalesce(
                pl.col(s.name).str.to_datetime(fmt, strict=False).dt.replace_time_zone(None)
                for fmt in formats
            )
        )
        .to_series()
    )


def _numeric(s: pl.Series, kind: str) -> pl.Series:
    if kind == "currency":
        s = s.str.replace_all(MONEY, "")
    if kind == "percent":
        s = s.str.strip_suffix("%").str.strip_chars_end()
    comma = s.str.contains(",", literal=True)
    if comma.any():
        s = s.set(comma & ~s.str.contains(GROUPED), None).str.replace_all(",", "", literal=True)
    if kind == "discrete":
        return s.cast(pl.Int64, strict=False)
    values = s.cast(pl.Float64, strict=False)
    return values.set(~values.is_finite(), None)


def _convert(values: pl.Series, kind: str, image_root: Path | None) -> tuple[pl.Series, int, int, int]:
    """Return typed values, invalid count, range failures and missing files."""
    s = values.str.strip_chars()
    outside = missing_files = 0
    if kind in NUMERIC:
        s = _numeric(s, kind)
        bounds = (0, 100) if kind == "percent" and _bounded_percent(values.name) else RANGES.get(kind)
        if bounds:
            bad_range = ~s.is_between(*bounds)
            outside = int(bad_range.sum())
            s = s.set(bad_range, None)
    elif kind in {"datetime", "time"}:
        s = _temporal(s, kind)
    elif kind == "boolean":
        mapping = {**dict.fromkeys(TRUE, True), **dict.fromkeys(FALSE, False)}
        s = s.str.to_lowercase().replace_strict(mapping, default=None, return_dtype=pl.Boolean)
    elif kind in {"list", "json"}:
        s = pl.Series(s.name, (v if v and structured(v) == kind else None for v in s), dtype=pl.String)
    elif kind in {"email", "url", "image"}:
        pattern = {"email": EMAIL, "url": URL, "image": IMAGE}[kind]
        s = s.set(~s.str.contains(pattern), None)
        if kind == "image" and image_root:
            absent = [path for path in s.drop_nulls().unique() if not file_exists(image_root, path)]
            if absent:
                mask = s.is_in(absent)
                missing_files = int(mask.sum())
                s = s.set(mask, None)
    else:
        return values, 0, 0, 0
    invalid = s.null_count() - values.null_count()
    return s, invalid, outside, missing_files


def profile(
    df: pl.DataFrame,
    *,
    overrides: dict[str, str] | None = None,
    model: Pipeline | None = None,
    image_root: Path | None = None,
    sample_size: int = 2000,
    literal_columns: frozenset[str] = frozenset(),
    thresholds: tuple[float, float, float] = (0.9, 0.7, 0.5),
) -> tuple[pl.DataFrame, dict[str, ColumnProfile]]:
    """Infer on a reproducible sample. Count missing, unique and invalid over all rows."""
    if sample_size < 1:
        raise ValueError("표본 크기는 1 이상이어야 합니다.")
    if not 1 >= thresholds[0] >= thresholds[1] >= thresholds[2] >= 0:
        raise ValueError("신뢰도 기준은 0과 1 사이에서 내림차순이어야 합니다.")
    profiles: dict[str, ColumnProfile] = {}
    typed: list[pl.Series] = []
    for source in df:
        name = source.name
        physical = _physical(source)
        values = strings(source)
        codes = missing_codes(values, literal=name in literal_columns)
        if codes.max():
            values = values.set(codes > 0, None)
        present = values.drop_nulls()
        total = len(present)
        unique = present.n_unique()
        if total > sample_size:
            indices = np.random.default_rng(79).choice(total, sample_size, replace=False)
            present = present.gather(np.sort(indices))
        sample = present.str.strip_chars().to_list()
        f = features(sample)
        f["null_ratio"] = values.null_count() / max(1, df.height)
        f["unique_ratio"] = unique / max(1, total)
        f["repetition_ratio"] = 1 - f["unique_ratio"] if total else 0.0
        if physical == "String" and total > sample_size and f["numeric_ratio"] > 0:
            f["leading_zero_ratio"] = int(values.str.contains(r"^\s*0\d+\s*$").sum()) / total
        override = (overrides or {}).get(name)
        label, confidence, reason, candidates = route(
            name,
            physical,
            sample,
            f,
            override=override,
            model=model,
            image_root=image_root,
            thresholds=thresholds,
        )
        if (
            (override is None or override == "datetime")
            and label != "identifier"
            and sample
            and (
                sum(bool(re.fullmatch(r"\d{1,2}/\d{1,2}/\d{4}", v)) for v in sample) >= 0.8 * len(sample)
            )
        ):
            order = _date_order(values)
            if order:
                pattern = r"$3-$2-$1" if order.startswith("일") else r"$3-$1-$2"
                values = values.str.strip_chars().str.replace(r"^(\d{1,2})/(\d{1,2})/(\d{4})$", pattern)
                label, confidence, candidates = "datetime", 0.98, {"datetime": 0.98}
                reason = f"12를 넘는 일자 표기를 확인해 {order} 순서로 읽었습니다."
            else:
                label, confidence, candidates = "unknown", 0.0, {"unknown": 1.0}
                reason = "월과 일의 순서가 불명확합니다. 연도-월-일 형식으로 변환해 주세요."
        if label == "discrete" and not override and total > sample_size:
            extra = values.filter(values.str.contains(r"[.eE]"))
            if len(extra) and _numeric(extra.str.strip_chars(), "continuous").count():
                label, candidates = "continuous", {"continuous": confidence}
                reason = "전체 열에서 표본에 없던 소수 또는 지수 표기 숫자를 확인했습니다."
        if label == "currency":
            units = _currency_units(values)
            if len(units) > 1:
                label, confidence, candidates = "mixed", 1.0, {"mixed": 1.0}
                reason = f"통화 단위({', '.join(sorted(units))})가 달라 합산하지 않습니다."
                f["currency_units"] = float(len(units))
        converted, invalid, outside, missing_files = _convert(values, label, image_root)
        typed.append(converted.rename(name))
        profiles[name] = ColumnProfile(
            name,
            "DateTime" if physical == "Time" else physical,
            label,
            confidence,
            reason,
            f,
            candidates,
            values.null_count(),
            unique,
            invalid,
            outside,
            missing_files,
            name in literal_columns,
        )
    return pl.DataFrame(typed), profiles
