from pathlib import Path

import polars as pl
import pytest
from streamlit.testing.v1 import AppTest

from autoeda.database.relationship import infer_relationships, integrity_stats


def test_measurements_and_unrelated_identifiers_are_not_keys() -> None:
    values = [1, 2, 3]
    frame = pl.DataFrame(
        {
            col: values
            for col in ("amount", "fee", "qty", "paid", "count", "price", "매출", "금액", "year")
        }
    )
    assert not infer_relationships(
        {
            "a": frame.with_columns(account_id=pl.Series(values)),
            "b": frame.with_columns(account=pl.Series(values)),
        }
    )


def test_parent_choice_is_independent_of_display_order_and_other_tables() -> None:
    rows = pl.DataFrame({"site_id": [1, 1, 2, 4, 4, None]})
    directory = pl.DataFrame({"site_id": [1, 2, 3]})
    tables = {"visits": rows, "sites": directory}
    subset = directory.head(1).with_columns(year=2024)
    extra = {f"sample_{n}": subset for n in range(8)}
    for case in (tables, tables | extra, extra | tables):
        stats = integrity_stats(case, "visits", list(reversed(infer_relationships(case))))
        assert [c.right.table for c in stats.checks] == ["sites"]
        assert (stats.valid, stats.matched, stats.missing, stats.ratio) == (5, 3, 2, 3 / 5)


@pytest.mark.parametrize("keys", [[1, 1], [1, None], [], ["1", "2"]])
def test_invalid_parent_is_never_used_for_integrity(keys: list[object]) -> None:
    tables = {"visits": pl.DataFrame({"site_id": [1, 1, 2]}), "sites": pl.DataFrame({"site_id": keys})}
    assert not infer_relationships(tables)[0].automatic
    assert integrity_stats(tables, "visits").ratio is None


def test_compound_reference_counts_whole_rows() -> None:
    tables = {
        "visits": pl.DataFrame({"지점코드": [1, 1, 1, 2, None], "연도": [2023, 2023, 2024, None, 2023]}),
        "periods": pl.DataFrame({"지점코드": [1, 1], "연도": [2023, 2025]}),
    }
    result = integrity_stats(tables, "visits")
    assert (result.valid, result.matched, result.missing) == (3, 2, 1)
    assert result.checks[0].right.columns == ("지점코드", "연도")
    assert result.checks[0].left.nulls == 2


def test_manual_or_compound_default_in_builder(tmp_path: Path) -> None:
    app = AppTest.from_string(
        f"""
from pathlib import Path
import polars as pl
import streamlit as st
from autoeda.ui.sql_page import render
tables = {{
    "visits": pl.DataFrame({{"fee":[20,30] * 600, "site_id":[1,1] * 600, "year":[2023,2024] * 600}}),
    "rates": pl.DataFrame({{"fee":[20,30], "site_id":[1,1], "year":[2023,2024]}}),
    "other": pl.DataFrame({{"fee":[20,30]}}),
}}
render(tables, Path({str(tmp_path / "sql.db")!r}))
""",
        default_timeout=20,
    ).run()
    app.radio(key="sql_mode").set_value("쿼리 만들기").run()
    app.multiselect(key="sql_targets").select("rates").run()
    app.button(key="sql_preview").click().run()
    assert not app.exception and not app.error
    result = app.session_state["sql_result"]
    assert result.joins[0].left.columns == ("site_id", "year")
    assert result.frame.height == result.joins[0].output_rows == 1200
    assert result.limit is None
    app.multiselect(key="sql_targets").set_value(["other"]).run()
    assert not app.exception and app.button(key="sql_preview").disabled
    assert "sql_result" not in app.session_state
    next(item for item in app.multiselect if item.label == "왼쪽 키").select('"visits"."fee"').run()
    next(item for item in app.multiselect if item.label == "오른쪽 키").select('"other"."fee"').run()
    assert not app.exception and not app.button(key="sql_preview").disabled
