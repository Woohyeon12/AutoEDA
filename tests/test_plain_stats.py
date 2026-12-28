import json

from streamlit.testing.v1 import AppTest

from autoeda.statistics import hypothesis as h
from autoeda.ui.stat_pages import _reading


def test_plain_reading_follows_the_selected_hypothesis() -> None:
    assert "단위근" in _reading(h.STATIONARITY, "ADF")
    assert "일정한 수준" in _reading(h.STATIONARITY, "KPSS")
    assert "직선" in _reading(h.CORRELATIONS, "Pearson")
    assert "순위" in _reading(h.CORRELATIONS, "Kendall")
    assert "평균" in _reading(h.PAIRED, "Paired t-test")
    assert "대칭" in _reading(h.PAIRED, "Wilcoxon")
    assert "범주" in _reading(h.INDEPENDENCE, "Chi-square")
    assert "퍼진 정도" in _reading(h.GROUPS, "Levene")
    assert "분포" in _reading(h.GROUPS, "Kruskal-Wallis")
    assert "평균" in _reading(h.GROUPS, "ANOVA")


def test_reading_and_data_agree_when_switching_views() -> None:
    app = AppTest.from_string(
        """
import polars as pl
import streamlit as st
from autoeda.ui.stat_pages import render
df = pl.DataFrame({"x": list(range(1, 11)), "y": list(range(10, 0, -1))})
page = st.radio("view", ["statistics", "outliers", "relationships"])
render(page, df, df, dict.fromkeys(df.columns, "discrete"))
""",
        default_timeout=30,
    ).run()
    assert not app.exception
    assert "종 모양" in app.selectbox(key="stat_family").options[0]
    assert any("확정할 수는 없습니다" in c.value for c in app.caption)
    app.selectbox(key="stat_family").select("상관관계").run()
    assert not app.exception
    assert any("p값은" in c.value for c in app.caption)
    assert any("원인을 알 수는 없습니다" in c.value for c in app.caption)
    result = app.session_state["stat_result"]
    assert result["reject"] and result["effect"] < -0.99
    assert any("근거가 있습니다" in item.value for item in app.markdown)
    json.dumps(result, allow_nan=False)
    app.radio[0].set_value("outliers").run()
    assert not app.exception and any("가운데 절반" in c.value for c in app.caption)
    app.radio[0].set_value("relationships").run()
    assert not app.exception and any("100.0%" in c.value and "원인" in c.value for c in app.caption)
