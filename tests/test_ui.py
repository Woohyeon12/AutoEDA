"""Exercise the public Streamlit entry point with a disposable history directory."""

import json
import os
from io import BytesIO
from pathlib import Path

import pytest
from pypdf import PdfReader
from streamlit.testing.v1 import AppTest

from autoeda.loaders.mcp import locate
from autoeda.settings import ROOT


@pytest.fixture
def app(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> AppTest:
    monkeypatch.setenv("AUTOEDA_HOME", str(tmp_path))
    return AppTest.from_file(str(ROOT / "app.py"), default_timeout=60)


def test_start_without_mcp(app: AppTest, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv("MCP_DATA_DIR", str(tmp_path / "missing"))
    app.run()
    assert not app.exception and not app.error
    assert not app.session_state["meta"]
    assert app.get("file_uploader") and app.sidebar.radio


@pytest.fixture
def mcp_app(app: AppTest) -> AppTest:
    root, _ = locate()
    if not all((root / file).is_file() for file in ("test.sqlite", "companies.sqlite")):
        pytest.skip("로컬 MCP 사본이 없습니다.")
    app.query_params["source"] = "mcp"
    app.run()
    assert not app.exception and not app.error
    return app


def test_mcp_views(mcp_app: AppTest) -> None:
    app = mcp_app
    state = app.session_state

    def visit(page: str) -> None:
        app.radio(key="page").set_value(page).run()
        assert state["page"] == page and not app.exception and not app.error, page

    for table in ("annual", "company_year", "finance", "tech", "companies", "monthly"):
        app.selectbox(key="current").select(table).run()
        assert not app.exception and not app.error, table
        assert app.metric[0].value == f"{state['tables'][table].raw.height:,}"
        if table == "companies":
            visit("category")
            app.selectbox(key="view_category").select("sector").run()
            assert app.dataframe and not app.exception and not app.error

    visit("explorer")
    monthly = state["tables"]["monthly"].raw
    app.text_input[0].set_value(str(monthly["month"][0])[:7]).run()
    assert len(app.dataframe[0].value) == 1
    visit("schema")
    assert len(app.dataframe[0].value) == monthly.width
    next(b for b in app.button if b.label == "적용").click().run()
    assert not app.exception and state["tables"]["monthly"].raw.equals(monthly)
    for page in ("quality", "time", "numeric", "relationships", "outliers"):
        visit(page)
        assert app.get("plotly_chart"), page
    visit("statistics")
    assert "p_value" in state["stat_result"]
    visit("reports")
    next(r for r in app.radio if r.label == "형식").set_value("json")
    next(b for b in app.button if b.label == "보고서 생성").click().run()
    kind, payload = state["report_file"]
    assert kind == "json" and json.loads(payload)
    visit("statistics")
    assert "report_file" not in state
    visit("settings")
    app.slider[0].set_value(7)
    next(b for b in app.button if b.label == "다시 분석").click().run()
    assert not app.exception and not app.error
    assert state["config"].top_n == 7 and state["tables"]["monthly"].raw.equals(monthly)


def test_mcp_dashboard_sql_and_import(mcp_app: AppTest) -> None:
    app = mcp_app
    state = app.session_state
    annual = state["tables"]["annual"].raw
    total = annual["patent_count"].sum()
    assert total == state["meta"]["counts"]["patent"]
    assert f"{total:,}" in {metric.value for metric in app.metric}
    app.selectbox(key="current").select("annual").run()
    assert not app.exception and not app.error
    assert state["page"] == "overview" and state["active"] == "annual"
    assert app.metric[0].value == f"{annual.height:,}"
    if (Path(os.getenv("WINDIR", "C:/Windows")) / "Fonts/malgunbd.ttf").is_file():
        app.radio(key="page").set_value("reports").run()
        next(
            button for button in app.button if "MCP" in button.label and "PDF" in button.label
        ).click().run()
        assert not app.exception and not app.error
        pages = PdfReader(BytesIO(state["report_corpus"])).pages
        assert len(pages) == 2
        assert f"{total:,}건" in pages[0].extract_text()
        verified = state["meta"]["finance"]["verified_rows"]
        assert f"{verified:,}행" in pages[1].extract_text()

    app.radio(key="page").set_value("sql").run()
    sql = "SELECT SUM(patent_count) AS patents FROM annual"
    app.text_area(key="sql_editor").set_value(sql)
    app.button(key="sql_preview").click().run()
    assert not app.exception and not app.error
    assert state["sql_result"].frame.item() == total
    assert "query_result" not in state["tables"]
    app.button(key="sql_use").click().run()
    assert not app.exception and not app.error
    assert state["current"] == "query_result"
    assert state["tables"]["query_result"].raw.item() == total

    app.radio(key="page").set_value("import").run()
    next(box for box in app.selectbox if box.label == "자료").select("patents").run()
    year = int(str(state["meta"]["ranges"]["patents"][0])[:4])
    next(box for box in app.selectbox if box.label == "연도").select(year)
    app.button(key="load_doc").click().run()
    assert not app.exception and not app.error
    assert state["current"] == "patents"
    patents = state["tables"]["patents"].raw
    assert patents.height == annual.filter(year=year)["patent_count"].item()
    assert "title" in patents.columns and "abstract" not in patents.columns
