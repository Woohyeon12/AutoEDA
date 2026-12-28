import math
from typing import cast

import numpy as np
import polars as pl

from .descriptive import fences, finite


def outlier_mask(
    series: pl.Series,
    method: str = "iqr",
    *,
    lower: float | None = None,
    upper: float | None = None,
    window: int = 20,
) -> pl.Series:
    """Row-aligned flags. Rolling estimates use previous rows only."""
    x = finite(series)
    if method == "domain":
        if (
            lower is None
            or upper is None
            or not math.isfinite(lower)
            or not math.isfinite(upper)
            or lower > upper
        ):
            raise ValueError("허용 최솟값과 최댓값을 확인하세요.")
        flag = ~x.is_between(lower, upper)
    elif method == "rolling":
        if window < 2:
            raise ValueError("이동 구간은 2개 행 이상이어야 합니다.")
        past = x.shift(1)
        flag = (x - past.rolling_mean(window)).abs() > 3 * past.rolling_std(window)
    elif method not in {"iqr", "extreme", "zscore", "modified_zscore"}:
        raise ValueError("지원하지 않는 탐지 방식입니다.")
    elif x.count() < 2:
        return x.is_not_null() & False
    elif method in {"iqr", "extreme"}:
        b = fences(x)
        radius = b["iqr"] * (3 if method == "extreme" else 1.5)
        flag = ~x.is_between(b["q1"] - radius, b["q3"] + radius)
    elif method == "zscore":
        flag = (x - x.mean()).abs() > 3 * cast(float, x.std())
    else:
        dev = (x - x.median()).abs()
        mad = cast(float, dev.median())
        if not mad:
            raise ValueError("중앙절대편차(MAD)가 0입니다. 업무 규칙에서 허용 범위를 지정하세요.")
        flag = dev * 0.67448975 > 3.5 * mad
    return flag.fill_null(False)


def multivariate_mask(
    data: pl.DataFrame, method: str, *, eps: float = 0.5, min_samples: int = 5
) -> pl.Series:
    """Use complete observations and preserve source row positions."""
    from sklearn.cluster import DBSCAN
    from sklearn.ensemble import IsolationForest
    from sklearn.neighbors import LocalOutlierFactor
    from sklearn.preprocessing import StandardScaler

    values = data.cast(pl.Float64, strict=False).to_numpy()
    valid = np.isfinite(values).all(axis=1)
    n = int(valid.sum())
    if data.width < 2 or n < 3:
        raise ValueError("수치 열 2개와 결측이 없는 행 3개 이상이 필요합니다.")
    if method in ("lof", "dbscan") and n > 5000:
        raise ValueError(
            "거리 계산은 최대 5,000행입니다. SQL에서 행을 제한하거나 Isolation Forest를 사용하세요."
        )
    if np.count_nonzero(np.ptp(values[valid], axis=0)) < 2:
        raise ValueError("서로 다른 값이 있는 수치 열을 2개 이상 선택하세요.")
    scaled = StandardScaler().fit_transform(values[valid])
    if method == "isolation":
        labels = IsolationForest(random_state=42).fit_predict(scaled)
    elif method == "lof":
        labels = LocalOutlierFactor(n_neighbors=min(20, n - 1)).fit_predict(scaled)
    elif method == "dbscan":
        if min_samples > n or min_samples < 2 or eps <= 0:
            raise ValueError("최소 표본 수는 유효 행 수 이하, 반경은 양수여야 합니다.")
        labels = DBSCAN(eps=eps, min_samples=min_samples).fit_predict(scaled)
    else:
        raise ValueError("지원하지 않는 다변량 탐지 방식입니다.")
    flags = np.zeros(data.height, dtype=bool)
    flags[valid] = labels == -1
    return pl.Series("outlier", flags)
