import json

import numpy as np
import polars as pl
import pytest

from autoeda.statistics import describe, multivariate_mask, outlier_mask
from autoeda.statistics import hypothesis as h
from autoeda.statistics.relationship import prepare, recommend, route, selected_rows


def test_summary_with_missing_and_nonfinite() -> None:
    x = pl.Series([1.0, 2.0, 3.0, 4.0, 20.0, float("inf"), None, float("nan")])
    result = describe(x)
    assert result["total"] == 8 and result["count"] == 5
    assert result["null_count"] == 1 and result["invalid"] == 2
    assert result["mean"] == 6 and result["variance"] == 62.5
    assert result["lower"] == -1 and result["upper"] == 7
    assert result["ci_low"] == pytest.approx(-3.8162158)
    assert result["outliers"] == result["extreme_outliers"] == 1
    assert outlier_mask(x).arg_true().to_list() == [4]
    json.dumps(result, allow_nan=False)
    for missing in [[], [None], [None, None]]:
        assert describe(pl.Series(missing))["mean"] is None
        assert not outlier_mask(pl.Series(missing)).any()
    assert describe(pl.Series([2, 2, 2]))["mode"] == 2
    assert describe(pl.Series([0, 0]))["cv"] is None


def test_anomalies_preserve_positions() -> None:
    x = pl.Series([None] + [1, 2, 3] * 20 + [100])
    for method in ("iqr", "extreme", "zscore", "modified_zscore", "rolling", "domain"):
        mask = outlier_mask(x, method, lower=1, upper=3)
        assert mask.arg_true().to_list() == [61] and mask.null_count() == 0
    with pytest.raises(ValueError):
        outlier_mask(x, "domain", lower=4, upper=1)
    with pytest.raises(ValueError):
        outlier_mask(pl.Series([1] * 10), "modified_zscore")
    data = pl.DataFrame({"x": x, "y": x**2})
    for method in ("isolation", "lof", "dbscan"):
        mask = multivariate_mask(data, method)
        assert len(mask) == 62 and mask[61] and not mask[0]
    with pytest.raises(ValueError):
        multivariate_mask(data.head(2), "lof")


@pytest.mark.parametrize(
    "family", [h.NORMALITY, h.STATIONARITY, h.CORRELATIONS, h.PAIRED, h.GROUPS, h.INDEPENDENCE]
)
def test_methods(family: tuple[str, ...]) -> None:
    rng = np.random.default_rng(99)
    for method in (*family, "자동"):
        x = pl.Series("x", rng.normal(size=60))
        y: pl.Series | None = pl.Series("y", rng.normal(size=60))
        if family in (h.NORMALITY, h.STATIONARITY):
            y = None
        if family == h.GROUPS:
            k = 2 if method in h.GROUPS[:2] else 3
            x = pl.Series("groups", np.arange(60) % k)
        if family == h.INDEPENDENCE:
            x = pl.Series("row", np.arange(60) % 2)
            y = pl.Series("col", rng.integers(2, size=60))
        r = h.test_result(family, x, y, method=method)
        assert 0 <= r["p_value"] <= 1
        assert r["design"] == "미확정" and r["reason"] and r["assumptions"]
        json.dumps(r, allow_nan=False)


def test_paired_and_sparse() -> None:
    x = pl.Series([1, None, 2, 3, 4, 5])
    y = pl.Series([1, 7, None, 3, 4, 5])
    r = h.test_result(h.CORRELATIONS, x, y, method="Pearson")
    assert r["n"] == 4 and r["effect"] == pytest.approx(1)
    r = h.test_result(h.INDEPENDENCE, pl.Series([0, 0, 1, 1]), pl.Series([0, 0, 1, 1]))
    assert r["method"] == "Fisher's exact" and r["p_value"] == pytest.approx(1 / 3)
    with pytest.raises(ValueError):
        h.test_result(h.PAIRED, x, y)
    with pytest.raises(ValueError):
        h.test_result(h.NORMALITY, pl.Series([1, 1, 1]))
    with pytest.raises(ValueError):
        h.test_result(h.STATIONARITY, x)


def test_pair_routing() -> None:
    data = pl.DataFrame(
        {"id": [1, 2, 3], "words": ["사과 사과 배", None, "배"], "v": [3, 4, 5], "w": [6, 8, 10]}
    )
    ranked = recommend(data, dict(id="identifier", words="text", v="continuous", w="currency"))
    assert ranked[0][:2] == ("v", "w")
    assert route("continuous", "text") == ("단어별 평균", True)
    assert route("identifier", "continuous") is None
    assert route("longitude", "latitude") == ("지리 분포", True)
    terms = prepare(data, "words", "v", "단어별 평균")
    assert sorted(terms["row"]) == [1, 1, 3]
    groups = pl.DataFrame({"g": [str(i) for i in range(100)], "v": range(100)})
    pair = prepare(groups, "g", "v", "집단별 분포")
    assert pair["x"].n_unique() == 21 and pair.height == 100


def test_group_selection_and_estimates() -> None:
    groups = pl.Series(["A"] * 4 + ["B"] * 4)
    response = pl.Series([1, 2, 3, 4, 3, 4, 5, 6])
    result = h.test_result(h.GROUPS, groups, response)
    assert result["method"] == "Welch's t-test"
    assert result["statistic"] == pytest.approx(-2 / np.sqrt(5 / 6))
    assert result["effect"] == -2
    assert result["ci"][0] < -2 < result["ci"][1]
    rank = h.test_result(h.GROUPS, groups, pl.Series([1, 1, 1, 2, 5, 6, 7, 8]))
    assert rank["method"] == "Mann-Whitney U" and rank["statistic"] == 0
    assert rank["effect"] == -1
    with pytest.raises(ValueError):
        h.test_result(h.GROUPS, groups, response, method="ANOVA")


def test_geography_and_pairwise_nulls() -> None:
    data = pl.DataFrame({"lat": [35.0, None, 37.0, 99.0], "lon": [129.0, 126.0, -182.0, 124.0]})
    pair = prepare(data, "lat", "lon", "지리 분포")
    assert pair["row"].to_list() == [1]
    assert not recommend(data.head(1), {"lat": "latitude", "lon": "longitude"})
    assert not recommend(data.head(0), {})


@pytest.mark.parametrize("seed", [0, 1, 3, 8])
def test_normality_calibration(seed: int) -> None:
    from statsmodels.stats.diagnostic import normal_ad

    x = np.random.default_rng(seed).normal(size=5200)
    r = h.test_result(h.NORMALITY, pl.Series(x))
    assert r["method"] == "Anderson-Darling"
    assert (r["statistic"], r["p_value"]) == pytest.approx(normal_ad(x))
    assert not r["warnings"]


@pytest.mark.parametrize("tail", [-1e300, 1e300])
def test_normality_heavy_tail(tail: float) -> None:
    values = pl.Series("units", [None, np.inf] + [0.0] * 5000 + [tail])
    r = h.test_result(h.NORMALITY, values, alpha=0.01)
    assert r["n"] == 5001 and r["excluded"] == 2
    assert r["statistic"] == pytest.approx(1931.586570521)
    assert r["reject"] and r["p_bound"] == "<" and 0 < r["p_value"] < 0.01
    assert any("이산형" in message for message in r["warnings"])
    json.dumps(r, allow_nan=False)


def test_relationship_top_ties_and_selected_cells() -> None:
    groups = pl.DataFrame({"label": [f"{i:02}" for i in range(22)], "v": [np.inf] + [1.0] * 21})
    for data in (groups, groups.reverse()):
        warnings: list[str] = []
        pair = prepare(data, "label", "v", "집단별 분포", warnings=warnings)
        assert "동률" in warnings[0]
        assert data["label"][pair.filter(x="기타 (합산)")["row"].item() - 1] == "21"

    data = pl.DataFrame({"terms": ["a b", "a", "b", "b"], "class": ["A", "B", "A", "B"]})
    cells = prepare(data, "terms", "class", "그룹별 키워드")
    assert selected_rows(cells, [["a", "A"], ["b", "B"]], True).to_list() == [1, 4]
    assert selected_rows(cells, [["a"], ["b"]], False).to_list() == [1, 2, 3, 4]


def test_year_and_zero_iqr_in_stat_pages() -> None:
    from streamlit.testing.v1 import AppTest

    app = AppTest.from_string(
        """
import polars as pl
import streamlit as st
from autoeda.ui.stat_pages import render

data = pl.DataFrame({"기준연도": [2021] * 5 + [2023] * 5, "units": [0] * 8 + [2, 3]})
page = st.radio("view", ["statistics", "outliers", "relationships"])
render(page, data, data, dict.fromkeys(data.columns, "discrete"))
""",
        default_timeout=30,
    ).run()
    assert not app.exception and app.session_state["stat_result"]["columns"] == ["units"]
    app.radio[0].set_value("outliers").run()
    assert not app.exception
    r = app.session_state["stat_result"]
    assert r["columns"] == ["units"] and r["count"] == 2 and "IQR" in r["warnings"][0]
    app.selectbox(key="stat_out_method").select("extreme").run()
    assert app.session_state["stat_result"]["count"] == 2 and "IQR" in app.warning[0].value
    app.radio[0].set_value("relationships").run()
    assert not app.exception
    assert app.session_state["stat_result"]["period"] == "연도"
    assert "빈 기간" in app.warning[0].value
    next(radio for radio in app.radio if radio.label == "집계 방식").set_value("합계").run()
    assert app.session_state["stat_result"]["groups"] == [
        {"x": "2021", "y": 0, "n": 5},
        {"x": "2023", "y": 5, "n": 5},
    ]
