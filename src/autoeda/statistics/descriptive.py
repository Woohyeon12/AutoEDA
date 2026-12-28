import math
from typing import Any, cast

import polars as pl


def finite(series: pl.Series) -> pl.Series:
    numeric = series.cast(pl.Float64, strict=False)
    return numeric.set(~numeric.is_finite().fill_null(False), None)


def fences(values: pl.Series) -> dict[str, float]:
    q1 = values.quantile(0.25, interpolation="linear")
    q3 = values.quantile(0.75, interpolation="linear")
    assert q1 is not None and q3 is not None
    iqr = q3 - q1
    return dict(q1=q1, q3=q3, iqr=iqr, lower=q1 - 1.5 * iqr, upper=q3 + 1.5 * iqr)


def describe(series: pl.Series) -> dict[str, Any]:
    """Sample moments, excess kurtosis, linear quartiles and 95% mean interval."""
    values = finite(series).drop_nulls()
    n, total, missing = len(values), len(series), series.null_count()
    result: dict[str, Any] = dict(
        total=total,
        count=n,
        null_count=missing,
        null_ratio=missing / total if total else 0.0,
        invalid=total - missing - n,
        outliers=0,
        extreme_outliers=0,
    )
    result.update(
        dict.fromkeys(
            "mean median mode min max sum std variance q1 q3 iqr lower upper "
            "skewness kurtosis cv ci_low ci_high".split()
        )
    )
    if not n:
        return result
    bounds = fences(values)
    mean = cast(float, values.mean())
    std = cast(float | None, values.std())
    minimum = cast(float, values.min())
    modes = values.mode()
    result.update(
        **bounds,
        mean=mean,
        median=values.median(),
        mode=modes.min() if len(modes) < n or n == 1 else None,
        min=minimum,
        max=values.max(),
        sum=values.sum(),
        std=std,
        variance=values.var(),
        skewness=values.skew(bias=False) if n >= 3 and std else None,
        kurtosis=values.kurtosis(bias=False) if n >= 4 and std else None,
        cv=std / mean if std is not None and mean > 0 and minimum >= 0 else None,
        outliers=(~values.is_between(bounds["lower"], bounds["upper"])).sum(),
        extreme_outliers=(
            ~values.is_between(bounds["q1"] - 3 * bounds["iqr"], bounds["q3"] + 3 * bounds["iqr"])
        ).sum(),
    )
    if std is not None:
        from scipy.special import stdtrit

        margin = float(stdtrit(n - 1, 0.975)) * std / math.sqrt(n)
        result.update(ci_low=mean - margin, ci_high=mean + margin)
    return {k: None if isinstance(v, float) and not math.isfinite(v) else v for k, v in result.items()}
