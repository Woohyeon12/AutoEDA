"""Two-sided tests on complete observations. No UI or plotting dependencies."""

import math
import warnings
from typing import Any

import numpy as np
import polars as pl

from .descriptive import finite

NORMALITY = ("Shapiro-Wilk", "Anderson-Darling")
STATIONARITY = ("ADF", "KPSS")
CORRELATIONS = ("Pearson", "Spearman", "Kendall")
PAIRED = ("Paired t-test", "Wilcoxon")
GROUPS = ("Welch's t-test", "Mann-Whitney U", "ANOVA", "Welch ANOVA", "Kruskal-Wallis", "Levene")
INDEPENDENCE = ("Chi-square", "Fisher's exact")


def contingency(x: pl.Series, y: pl.Series) -> tuple[list[str], list[str], np.ndarray]:
    """Return sorted labels and counts without constructing a sparse high-cardinality grid."""
    a, i = np.unique(x.cast(pl.String).to_numpy(), return_inverse=True)
    b, j = np.unique(y.cast(pl.String).to_numpy(), return_inverse=True)
    if len(a) * len(b) > 10000 or min(len(a), len(b)) < 2:
        raise ValueError("각 열에 범주가 2개 이상이고 교차표가 10,000칸 이하여야 합니다.")
    counts = np.zeros((len(a), len(b)), dtype=np.int64)
    np.add.at(counts, (i, j), 1)
    return a.tolist(), b.tolist(), counts


def _normal(x: np.ndarray) -> bool:
    from scipy.stats import shapiro

    sample = np.random.default_rng(42).choice(x, 5000, replace=False) if len(x) > 5000 else x
    return bool(len(sample) >= 3 and sample.min() < sample.max() and shapiro(sample).pvalue >= 0.05)


def _anderson_normal(x: np.ndarray, result: dict[str, Any]) -> tuple[float, float]:
    """Fit the normal parameters and use the statsmodels normal_ad calibration."""
    from scipy.special import log_ndtr

    n = len(x)
    z = (np.sort(x) - x.mean()) / x.std(ddof=1)
    # log(1 - cdf(z)) loses the entire upper tail when cdf(z) rounds to one.
    weights = (2 * np.arange(n) + 1) / n
    stat = float(-n - np.sum(weights * (log_ndtr(z) + log_ndtr(-z[::-1]))))
    a = stat * (1 + 0.75 / n + 2.25 / n**2)
    if a < 0.2:
        p = -math.expm1(-13.436 + 101.14 * a - 223.73 * a**2)
    elif a < 0.34:
        p = -math.expm1(-8.318 + 42.796 * a - 59.938 * a**2)
    elif a < 0.6:
        p = math.exp(0.9177 - 4.279 * a - 1.38 * a**2)
    elif a <= 13:
        p = math.exp(1.2937 - 5.709 * a + 0.0186 * a**2)
    else:
        # Beyond the calibrated range report a bound, never extrapolate the quadratic.
        p = 1e-30
        result["p_bound"] = "<"
        result["warnings"].append("검정통계량이 근사식의 범위를 넘어 p값의 상한만 표시합니다.")
    return stat, p


def _groups(data: pl.DataFrame) -> tuple[list[str], list[np.ndarray]]:
    if not 2 <= data["x"].n_unique() <= 100:
        raise ValueError("유효한 집단 수가 2~100개여야 합니다.")
    parts = data.sort("x").partition_by("x", maintain_order=True)
    if min(map(len, parts)) < 2:
        raise ValueError("집단별 유효 표본이 2개 이상 필요합니다.")
    return [str(p["x"][0]) for p in parts], [p["y"].to_numpy() for p in parts]


def test_result(
    family: tuple[str, ...],
    x: pl.Series,
    y: pl.Series | None = None,
    *,
    method: str = "자동",
    alpha: float = 0.05,
    confirmed: bool = False,
) -> dict[str, Any]:
    """Groups use X labels and Y values. Paired samples preserve original row pairs."""
    if method != "자동" and method not in family or not 0 < alpha < 1:
        raise ValueError("검정 방법이나 유의수준을 확인하세요.")
    if method == "KPSS" and not 0.01 <= alpha <= 0.10:
        raise ValueError("KPSS 참조표의 유의수준 범위는 0.01~0.10입니다.")
    if family not in (NORMALITY, STATIONARITY) and (y is None or len(x) != len(y)):
        raise ValueError("행 수가 같은 두 열이 필요합니다.")
    frame = {"x": x.cast(pl.String) if family in (INDEPENDENCE, GROUPS) else finite(x)}
    if y is not None:
        frame["y"] = y.cast(pl.String) if family == INDEPENDENCE else finite(y)
    data = pl.DataFrame(frame).drop_nulls()
    n = len(data)
    if n < 3 or (family != PAIRED and any(col.n_unique() == 1 for col in data)):
        raise ValueError("서로 다른 값이 있는 유효 행이 3개 이상 필요합니다.")
    if family == STATIONARITY and (n < 10 or n < len(x)):
        raise ValueError("결측이 없고 시간순으로 정렬된 값 10개 이상이 필요합니다.")
    result: dict[str, Any] = {
        "columns": [x.name] + ([y.name] if y is not None else []),
        "n": n,
        "excluded": len(x) - n,
        "alpha": alpha,
        "correction": "없음 · 단일 검정",
        "design": "사용자 확인" if confirmed else "미확정",
        "effect": None,
        "effect_name": "해당 없음",
        "ci": None,
        "ci_target": "제공하지 않음",
        "reason": "사용자가 선택한 검정",
        "warnings": [],
    }
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        stat, p = _run(family, method, data, result)
    result["warnings"].extend(dict.fromkeys(str(w.message) for w in caught))
    if not math.isfinite(stat) or not math.isfinite(p):
        raise ValueError("통계량이 정의되지 않습니다. 집단별 분산과 유효값을 확인하세요.")
    result.update(
        statistic=float(stat),
        p_value=float(p),
        reject=bool(p < alpha or (p == alpha and result.get("p_bound") == "<")),
    )
    if result["effect"] is not None:
        effect = float(result["effect"])
        result["effect"] = effect if math.isfinite(effect) else None
    if result["ci"] is not None:
        result["ci"] = [float(v) if math.isfinite(v) else None for v in result["ci"]]
    return result


def _run(
    family: tuple[str, ...], method: str, data: pl.DataFrame, r: dict[str, Any]
) -> tuple[float, float]:
    from scipy import stats

    a = data["x"].to_numpy()
    auto = method == "자동"
    level = 1 - r["alpha"]
    r["method"] = family[0] if auto else method
    if family == NORMALITY:
        if auto:
            r.update(
                method=NORMALITY[int(len(a) > 5000)],
                reason="5,000건 이하는 Shapiro-Wilk, 초과 시 Anderson-Darling",
            )
        r.update(null="모집단은 정규분포를 따른다.", assumptions="독립적으로 추출한 연속형 관측값")
        if np.all(a == np.trunc(a)):
            r["warnings"].append(
                "값이 모두 정수입니다. 건수 등 이산형 자료는 연속형 정규분포를 가정한 검정의 p값을 참고용으로만 보세요."
            )
        # Both normality tests are scale invariant. Avoid overflow in the variance.
        a = a / np.max(np.abs(a))
        if r["method"] == "Shapiro-Wilk":
            if len(a) > 5000:
                raise ValueError("5,000건 초과 시 Anderson-Darling을 선택하세요.")
            return tuple(stats.shapiro(a))
        return _anderson_normal(a, r)

    if family == STATIONARITY:
        from statsmodels.tsa.stattools import adfuller, kpss

        if auto:
            r["reason"] = "시계열 단위근 여부를 확인하는 ADF 검정"
        r.update(assumptions="등간격 시간순 관측값, 상수항 포함, 추세항 없음")
        if r["method"] == "ADF":
            # Bound the lag design matrix for large time series.
            lag = min(12, len(a) // 2 - 2)
            value, p, used, n = adfuller(a, maxlag=lag, autolag="AIC")[:4]
            r.update(null="시계열에 단위근이 있다.", lag=int(used), n=int(n))
        else:
            value, p, used = kpss(a, nlags="auto")[:3]
            r.update(null="시계열은 수준 정상성을 갖는다.", lag=int(used))
            if p in (0.01, 0.1):
                r["p_bound"] = "<" if p == 0.01 else ">"
                r["warnings"].append("KPSS p값이 참조표의 범위를 벗어나 경곗값으로 표시합니다.")
        return value, p

    b = data["y"].to_numpy()
    if family == INDEPENDENCE:
        rows, cols, counts = contingency(data["x"], data["y"])
        chi, p, _, expected = stats.chi2_contingency(counts, correction=False)
        sparse = expected.min() < 5
        if auto:
            r.update(
                method=INDEPENDENCE[int(counts.shape == (2, 2) and sparse)],
                reason="기대빈도 5 미만인 2×2 표에는 Fisher, 그 외에는 카이제곱 검정",
            )
        r.update(null="두 범주형 변수는 서로 독립이다.", assumptions="독립 관측, 중복 없는 범주 분류")
        if r["method"] == "Fisher's exact":
            if counts.shape != (2, 2):
                raise ValueError("Fisher 검정은 2×2 교차표를 선택하세요.")
            odds = stats.contingency.odds_ratio(counts)
            r.update(
                effect_name="조건부 오즈비",
                effect=odds.statistic,
                ci_target="조건부 오즈비",
                ci=odds.confidence_interval(confidence_level=level),
                rows=rows,
                columns_order=cols,
            )
            r["statistic_name"] = "관측표 확률"
            if math.isinf(odds.statistic):
                r["warnings"].append("조건부 오즈비가 무한대입니다.")
            probability = stats.hypergeom.pmf(counts[0, 0], len(a), counts[0].sum(), counts[:, 0].sum())
            return probability, stats.fisher_exact(counts).pvalue
        if sparse:
            r["warnings"].append("기대빈도 5 미만인 칸이 있어 근사 p값이 부정확할 수 있습니다.")
        r.update(effect_name="Cramér's V", effect=math.sqrt(chi / (len(a) * (min(counts.shape) - 1))))
        return chi, p

    if family == CORRELATIONS:
        if auto:
            r.update(
                method="Pearson" if _normal(a) and _normal(b) else "Spearman",
                reason="두 열 모두 Shapiro-Wilk p≥0.05이면 Pearson, 그 외에는 순위 상관",
            )
        name = r["method"]
        r.update(
            null=f"모집단 {name} 상관계수는 0이다.",
            effect_name=name,
            assumptions="독립 관측쌍, 선형 관계와 이변량 정규성"
            if name == "Pearson"
            else "독립 관측쌍, 단조 관계",
        )
        test = {"Pearson": stats.pearsonr, "Spearman": stats.spearmanr, "Kendall": stats.kendalltau}[
            name
        ](a, b)
        r["effect"] = test.statistic
        if name == "Pearson":
            r.update(ci=test.confidence_interval(confidence_level=level), ci_target="모상관계수")
        if name == "Spearman" and len(a) < 500:
            r["warnings"].append("소표본에서 Spearman의 점근적 p값은 부정확할 수 있습니다.")
        return test.statistic, test.pvalue

    if family == PAIRED:
        delta = a - b
        if auto:
            r.update(
                method=PAIRED[int(not _normal(delta))],
                reason="쌍별 차이에 대한 Shapiro-Wilk p≥0.05이면 대응 t, 그 외에는 Wilcoxon",
            )
        if not np.ptp(delta):
            raise ValueError("모든 쌍의 차이가 같습니다. 대응 검정이 적합하지 않습니다.")
        if r["method"] == "Wilcoxon":
            nonzero = delta[delta != 0]
            ranks = stats.rankdata(abs(nonzero))
            r.update(
                null="쌍별 차이 분포가 0에 대해 대칭이다.",
                assumptions="행별 대응, 쌍 간 독립, 대칭적인 차이",
                effect_name="순위 양분 상관",
                effect=np.dot(np.sign(nonzero), ranks) / ranks.sum(),
            )
            return tuple(stats.wilcoxon(delta))
        t = stats.ttest_rel(a, b)
        r.update(
            null="쌍별 평균 차이는 0이다.",
            assumptions="행별 대응, 쌍 간 독립, 차이의 정규성",
            effect_name="Cohen's dz",
            effect=delta.mean() / delta.std(ddof=1),
            ci_target="평균 차이 (X − Y)",
            ci=t.confidence_interval(confidence_level=level),
        )
        return t.statistic, t.pvalue

    if family != GROUPS:
        raise ValueError("지원하지 않는 검정입니다.")
    labels, groups = _groups(data)
    k = len(groups)
    r.update(groups=dict(zip(labels, map(len, groups))), assumptions="독립 표본, 서로 배타적인 집단")
    if auto:
        if not all(_normal(g) for g in groups):
            r.update(
                method="Mann-Whitney U" if k == 2 else "Kruskal-Wallis",
                reason="집단별 정규성 확인이 어렵거나 Shapiro-Wilk p<0.05이므로 순위 검정",
            )
        elif k == 2:
            r.update(
                method="Welch's t-test",
                reason="두 집단의 정규성 검토 후 등분산을 가정하지 않는 평균 비교",
            )
        else:
            equal = stats.levene(*groups).pvalue >= 0.05
            r.update(
                method="ANOVA" if equal else "Welch ANOVA",
                reason="집단별 정규성 검토 후 Levene p≥0.05이면 ANOVA, 그 외에는 Welch ANOVA",
            )
    name = r["method"]
    if name in GROUPS[:2] and k != 2 or name in GROUPS[2:5] and k < 3:
        raise ValueError("검정 방법과 집단 수가 맞지 않습니다. 자동 선택을 사용하세요.")
    if name == "Levene":
        r["null"] = "모든 집단의 분산이 같다."
        return tuple(stats.levene(*groups, center="median"))
    if name in ("Mann-Whitney U", "Kruskal-Wallis"):
        r["null"] = "집단 간 분포가 같다."
        if k == 2:
            u, p = stats.mannwhitneyu(*groups)
            r.update(effect_name="순위 양분 상관", effect=2 * u / (len(groups[0]) * len(groups[1])) - 1)
            return u, p
        h, p = stats.kruskal(*groups)
        r.update(effect_name="순위 ε²", effect=h / (len(a) - 1))
        return h, p
    r.update(
        null="모든 집단의 평균이 같다.",
        assumptions="독립 표본, 집단 내 정규성" + (", 등분산" if name == "ANOVA" else ""),
    )
    if k == 2:
        t = stats.ttest_ind(*groups, equal_var=False)
        r.update(
            effect_name="평균 차이",
            effect=groups[0].mean() - groups[1].mean(),
            ci_target=f"평균 차이 ({labels[0]} − {labels[1]})",
            ci=t.confidence_interval(confidence_level=level),
        )
        return t.statistic, t.pvalue
    overall = b.mean()
    between = sum(len(g) * (g.mean() - overall) ** 2 for g in groups)
    r.update(effect_name="기술적 η²", effect=between / np.sum((b - b.mean()) ** 2))
    return tuple(stats.f_oneway(*groups, equal_var=name == "ANOVA"))
