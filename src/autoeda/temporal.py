import re

import polars as pl


def is_year(series: pl.Series) -> bool:
    if not re.search(r"(?:^|[\s_.-])(?:year|yr)$|[연년]도$", series.name, re.I):
        return False
    valid = series.drop_nulls()
    if not len(valid):
        return False
    if valid.dtype == pl.String:
        return bool(valid.str.contains(r"^[1-9][0-9]{3}$").all())
    if not valid.dtype.is_numeric():
        return False
    return bool(valid.is_between(1000, 9999).all() and (valid % 1 == 0).all())


def is_calendar(series: pl.Series) -> bool:
    return series.dtype in (pl.Date, pl.Datetime, pl.Time) or is_year(series)


def has_gaps(dates: pl.Series, unit: str) -> bool:
    """Compare adjacent sorted periods without allocating the full calendar."""
    if len(dates) < 2:
        return False
    if dates.dtype == pl.String:
        suffix = {4: "-01-01", 7: "-01"}.get(len(dates[0]), "")
        dates = (dates + suffix).str.to_date("%Y-%m-%d")
    return bool((dates.shift(1).dt.offset_by(unit) != dates).any())


def precision(raw: pl.Series, clean: pl.Series) -> str:
    if is_year(clean):
        return "year"
    if clean.dtype == pl.Time:
        return "time"
    if clean.dtype == pl.Date or isinstance(clean.dtype, pl.Datetime):
        if clean.dtype != pl.Date and (clean.dt.time().cast(pl.Int64) != 0).any():
            return "datetime"
        if (
            raw.dtype == pl.String
            and clean.count()
            and raw.filter(clean.is_not_null())
            .str.strip_chars()
            .str.contains(r"^\d{4}[-/.]\d{1,2}$")
            .all()
        ):
            return "month"
        if re.search(r"(?:^|[\s_.-])month$|월$", clean.name, re.I) and (clean.dt.day() == 1).all():
            return "month"
    return "date"
