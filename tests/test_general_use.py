import json
from dataclasses import replace
from pathlib import Path

import polars as pl
import pytest
from streamlit.testing.v1 import AppTest

from autoeda.loaders import derived, read_csv
from autoeda.quality import missing_mask
from autoeda.reporting import export
from autoeda.services.pipeline import run
from autoeda.settings import ROOT, configure
from autoeda.temporal import has_gaps, is_year
from autoeda.visualization.charts import build, timeline

CONFIG = configure()


def test_calendar_and_row_counts_for_an_unrelated_csv() -> None:
    src = read_csv(
        (
            "기준연도,검사건수,온도,월,작업일,시각\n"
            "2022,10,2001,2022-01,2022-01-04,08:00\n"
            "2022,20,2002,2022-02,2022-02-06,09:10\n"
            "2024,0,2003,2024-04,2024-04-01,17:20\n"
        ).encode(),
        CONFIG,
    )
    table = run({"lab": src}, CONFIG)["lab"]
    y = table.clean["기준연도"]
    assert is_year(y) and not is_year(table.clean["온도"])
    assert not is_year(pl.Series("year", [2020.5]))
    assert not is_year(pl.Series("yr", ["0023", "2020"]))
    assert is_year(pl.Series("yr", ["2023", None]))
    assert {k: v.metrics.get("precision") for k, v in table.results.items()} == {
        "기준연도": "year",
        "검사건수": None,
        "온도": None,
        "월": "month",
        "작업일": "date",
        "시각": "time",
    }
    assert all(c["chart"] != "hour" for c in table.results["작업일"].charts)
    assert [c["chart"] for c in table.results["월"].charts] == ["timeline"]
    assert table.results["시각"].metrics["min"] == "08:00:00"
    assert "distinct_dates" not in table.results["시각"].metrics
    assert build(y, "timeline", CONFIG).fig.data[0].y == (2, 1)
    for op, expected in (("sum", (30, 0)), ("count", (2, 1)), ("mean", (15, 0))):
        chart = timeline(y, "1y", table.clean["검사건수"], op)
        assert chart.fig.data[0].y == expected and chart.fig.data[0].mode == "markers"
        assert chart.note and chart.selected([{"customdata": ["2022-01-01"]}], 3) == [0, 1]
    assert has_gaps(pl.Series(["1997", "1999"]), "1y")
    assert not has_gaps(pl.Series(["2020-12", "2021-01"]), "1mo")
    with pytest.raises(ValueError):
        timeline(y, op="sum")


def test_independent_error_counts_and_exports() -> None:
    raw = pl.DataFrame(
        {"fiscal_year": [2000] * 6 + [2090], "speed": [9] * 6 + [50], "load": [5] * 6 + [100]}
    )
    t = run({"machines": derived(raw, "equipment")}, CONFIG)["machines"]
    assert t.outliers == 2 and t.outlier_rows == 1
    assert t.results["speed"].warnings
    payload = json.loads(export("json", "machines", t, CONFIG, {}))
    assert (payload["outlier_cells"], payload["outlier_rows"]) == (2, 1)
    assert "2셀 / 1행" in export("html", "machines", t, CONFIG, {}).decode()
    assert t.raw.equals(raw)


def test_literal_tokens_are_an_explicit_per_column_choice() -> None:
    src = read_csv(b"region_code,tags,remark\nNA,[],NA\nEU,[0],ok\n,[],\n", CONFIG)
    src = replace(src, literal_columns=frozenset({"region_code", "tags"}))
    t = run({"labels": src}, CONFIG)["labels"]
    assert t.clean["region_code"].to_list() == ["NA", "EU", None]
    assert t.clean["tags"].to_list() == ["[]", "[0]", "[]"]
    assert t.profiles["remark"].missing == 2 and t.quality["missing"]["tags"]["empty_list"] == 0
    assert missing_mask(t.raw, literal_columns=src.literal_columns).sum().row(0) == (1, 0, 2)


def test_reference_violations_are_counted_and_explained() -> None:
    tables = run(
        {
            "sites": derived(pl.DataFrame({"site_id": ["A", "B"]}), "locations"),
            "logs": derived(pl.DataFrame({"site_id": ["A", "A", "X", "Y", None]}), "visits"),
        },
        CONFIG,
    )
    q = tables["logs"].quality
    assert q["components"]["integrity"] == 50
    assert "logs.site_id → sites.site_id" in q["formulas"]["integrity"]
    assert next(i["count"] for i in q["issues"] if i["code"] == "broken_reference") == 2
    assert tables["sites"].quality["components"]["integrity"] is None


def test_quality_panel_shows_only_excluded_original_values() -> None:
    app = AppTest.from_string(
        """
import polars as pl
from autoeda.loaders import derived
from autoeda.services.pipeline import run
from autoeda.settings import configure
from autoeda.ui.views import quality
df = pl.DataFrame({"latitude": ["91", "90", "0", "NA", "oops", None]})
t = run({"stations":derived(df, "observations")},configure())["stations"]
quality(t)
""",
        default_timeout=30,
    ).run()
    assert not app.exception and not app.error
    problems = next(t.value for t in app.dataframe if "status" in t.value)
    assert set(problems["status"]) == {"분석에서 제외", "결측"}
    original = next(t.value for t in app.dataframe if "latitude" in t.value)
    assert original["원본 행"].tolist() == [1, 5]
    assert original["latitude"].tolist() == ["91", "oops"]


def test_new_workspace_csv_and_sql_round_trip(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("AUTOEDA_HOME", str(tmp_path))
    app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=40).run()
    state = app.session_state
    assert not state["tables"] and not state["meta"] and app.tabs[0].label == "CSV 파일"
    src = read_csv(
        b"region_code,month,package_count,margin_pct\nNA,2020-01,55,-20%\nEU,2020-02,46,120%\n", CONFIG
    )
    state["tables"] = run({"annual": src}, CONFIG)
    state["nav"] = ("annual", "schema")
    app.run()
    assert not app.exception and not app.error
    assert app.selectbox(key="current").options[0].startswith("annual")
    app.checkbox(key="view_literal_region_code").set_value(True)
    next(b for b in app.button if b.label == "적용").click().run()
    assert not app.exception and not app.error
    assert state["tables"]["annual"].clean["region_code"][0] == "NA"
    app.radio(key="page").set_value("time").run()
    assert app.selectbox(key="view_period_unit_month").options == ["월", "연"]
    assert app.selectbox(key="view_period_measure").value == "package_count"
    assert app.selectbox(key="view_period_op_package_count").value == "합계"
    app.radio(key="page").set_value("sql").run()
    app.text_area(key="sql_editor").set_value(
        "SELECT region_code AS zone, margin_pct AS margin FROM annual LIMIT 2"
    )
    app.button(key="sql_preview").click().run()
    app.button(key="sql_use").click().run()
    assert not app.exception and not app.error
    t = state["tables"]["query_result"]
    assert t.types == {"zone": "identifier", "margin": "percent"}
    assert t.profiles["zone"].literal and t.clean["zone"][0] == "NA"
    assert t.clean["margin"].to_list() == [-20, 120]
    assert "LIMIT 2" in t.source.description and "SQL" in t.profiles["margin"].reason
