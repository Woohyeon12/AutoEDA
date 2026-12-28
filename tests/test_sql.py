from pathlib import Path

import polars as pl
import pytest
from polars.testing import assert_frame_equal
from streamlit.testing.v1 import AppTest

from autoeda.database.join_validator import check_join
from autoeda.database.query import quote, run_query
from autoeda.database.relationship import infer_relationships, integrity_ratio
from autoeda.database.saved import load_queries, save_query
from autoeda.ui.sql_page import _example


@pytest.fixture
def tables() -> dict[str, pl.DataFrame]:
    return {
        "orders": pl.DataFrame(
            {
                "customer_id": [1, 1, 2, 4, None],
                "product_id": [1, 1, 2, 1, 1],
                "quantity": [3, 1, 2, 4, 2],
            }
        ),
        "customers": pl.DataFrame({"customer_id": [1, 2], "region": ["서울", "부산"]}),
        "products": pl.DataFrame({"product_id": [1, 2], "product_name": ["A", "B"], "price": [20, 15]}),
    }


def test_example(tables: dict[str, pl.DataFrame]) -> None:
    result = run_query(tables, _example(tables) + ";")
    assert result.frame.rows() == [("서울", "A", 4, 80), ("부산", "B", 2, 30)]
    assert len(result.joins) == 2
    first = result.joins[0]
    assert first.integrity == 3 / 4
    assert first.left.nulls == 1
    assert first.cardinality == "N:1"
    assert not first.many_to_many
    assert "연결되지 않은 키 1행" in " ".join(first.warnings)
    assert tables["orders"].height == 5


def test_mcp_example() -> None:
    from autoeda.loaders.mcp import locate, snapshot

    root, checks = locate()
    if not checks or not all((root / name).is_file() for name in ("test.sqlite", "companies.sqlite")):
        pytest.skip("로컬 MCP 자료나 금액 검증 파일이 없습니다.")
    sources, _ = snapshot(root, checks)
    frames = {k: source.frame for k, source in sources.items()}
    result = run_query(frames, _example(frames))
    expected = (
        frames["finance"]
        .join(frames["companies"].select("stock_code", "sector"), on="stock_code", validate="m:1")
        .drop_nulls("sales_million")
        .group_by("year", "sector")
        .agg(company_count=pl.len().cast(pl.Int64), avg_sales_million=pl.col("sales_million").mean())
    )
    assert result.joins[0].cardinality == "N:1"
    assert_frame_equal(result.frame, expected, check_row_order=False)
    rel = next(
        rel
        for rel in infer_relationships(frames)
        if {rel.check.left.table, rel.check.right.table} == {"company_year", "finance"}
    )
    keys = ["stock_code", "year"]
    assert rel.automatic
    assert rel.check.left.columns == rel.check.right.columns == tuple(keys)
    expected_size = frames["company_year"].join(frames["finance"], on=keys, validate="1:1").height
    actual = run_query(frames, "SELECT * FROM company_year c JOIN finance f USING(stock_code, year)")
    assert actual.frame.height == rel.check.inner_rows == expected_size


def test_infer_and_integrity(tables: dict[str, pl.DataFrame]) -> None:
    tables["customers"] = tables["customers"].rename({"customer_id": "id"})
    rels = infer_relationships(tables)
    assert len(rels) == 2
    assert rels[0].check.right.table == "products"
    assert rels[1].check.right.column == "id"
    assert integrity_ratio(tables, "orders") == 8 / 9
    assert integrity_ratio(tables, "orders", rels) == 8 / 9
    assert integrity_ratio(tables, "customers") is None


@pytest.mark.parametrize(("kind", "expected"), [("INNER", 6), ("LEFT", 8), ("RIGHT", 7), ("FULL", 9)])
def test_cardinality(kind: str, expected: int) -> None:
    tables = {
        "a": pl.DataFrame({"k": [42, 42, 5, None]}),
        "b": pl.DataFrame({"k": [42, 42, 42, 4]}, schema={"k": pl.Int32}),
    }
    result = run_query(tables, f"SELECT * FROM a {kind} JOIN b USING(k)")
    check = result.joins[0]
    assert check.output_rows == result.frame.height == expected
    assert check.many_to_many and check.cardinality == "N:N"
    assert check.right.duplicates == 2
    assert check.matched_left == 2 and check.matched_right == 3
    assert any("합계" in w for w in check.warnings)
    assert any("JOIN에서 제외" in w for w in check.warnings) == (kind != "FULL")


def test_empty_and_unmatched() -> None:
    tables = {"a": pl.DataFrame({"k": [None, None]}), "b": pl.DataFrame({"k": [2]})}
    check = check_join(tables, "a", "k", "b", "k", "FULL")
    assert check.output_rows == 3 and check.integrity is None
    tables["a"] = pl.DataFrame({"k": [1]})
    result = run_query(tables, "SELECT a.k FROM a JOIN b ON b.k = a.k")
    assert result.frame.shape == (0, 1) and result.joins[0].integrity == 0
    tables["a"] = tables["a"].head(0)
    assert run_query(tables, "SELECT * FROM a").frame.shape == (0, 1)


def test_type_conflict(tables: dict[str, pl.DataFrame]) -> None:
    tables["customers"] = tables["customers"].cast({"customer_id": pl.String})
    assert any(rel.check.type_conflict for rel in infer_relationships(tables))
    with pytest.raises(ValueError, match="타입 충돌"):
        run_query(tables, _example(tables))


@pytest.mark.parametrize(
    "statement",
    [
        "",
        "SELECT 1",
        "SELECT * FROM orders; DELETE FROM orders",
        "COPY orders TO 'out.csv'",
        "PRAGMA show_tables",
        "SELECT * FROM read_csv('data.csv')",
        "SELECT * FROM 'data.parquet'",
        "SELECT * FROM range(5)",
        "SELECT * FROM information_schema.tables",
        "SELECT * FROM duckdb_tables()",
        "SELECT * FROM sqlite_master",
        "SELECT * FROM query('SELECT * FROM orders')",
        "SELECT current_setting('threads') FROM orders",
        "SELECT getenv('PATH') FROM orders",
        "SELECT version() FROM orders",
        "SELECT * FROM orders JOIN products ON 1=1",
        "SELECT * FROM orders INNER JOIN products ON orders.product_id=orders.product_id",
        "SELECT * FROM orders CROSS JOIN products",
        "SELECT * FROM orders JOIN products ON product_id=product_id",
        "SELECT * FROM orders AS o(id)",
        "SELECT * FROM orders AS o JOIN customers AS o USING(customer_id)",
        "SELECT * FROM (SELECT * FROM products)",
        "SELECT bad_column FROM orders",
        "SELECT * FROM ",
        "SELECT * FROM orders\0",
    ],
)
def test_invalid_sql(tables: dict[str, pl.DataFrame], statement: str) -> None:
    with pytest.raises(ValueError):
        run_query(tables, statement)


def test_identifiers_and_literals() -> None:
    name = '주문 "내역"'
    column = 'A"; DROP TABLE 데이터;--'
    tables = {name: pl.DataFrame({column: ["O'Brien"]})}
    sql = f"SELECT * FROM {quote(name)} WHERE {quote(column)} = 'O''Brien'"
    assert run_query(tables, sql).frame.equals(tables[name])


def test_result_cap(monkeypatch: pytest.MonkeyPatch) -> None:
    data = {"t": pl.DataFrame({"x": range(100_001)})}
    with pytest.raises(ValueError, match="LIMIT"):
        run_query(data, "SELECT * FROM t")
    assert run_query(data, "SELECT * FROM t LIMIT 20").frame.height == 20
    monkeypatch.setattr("autoeda.database.query.MAX_BYTES", 30)
    with pytest.raises(ValueError, match="MiB"):
        run_query(data, "SELECT * FROM t LIMIT 20")


def test_save_reload(tables: dict[str, pl.DataFrame], tmp_path: Path) -> None:
    path = tmp_path / "queries.db"
    assert load_queries(path) == {}
    sql = _example(tables)
    save_query(path, "고객별 매출", sql)
    with pytest.raises(ValueError):
        save_query(path, "고객별 매출", "other")
    with pytest.raises(ValueError):
        save_query(path, "  ", sql)
    assert run_query(tables, load_queries(path)["고객별 매출"]).frame.height == 2


def test_workspace(tmp_path: Path) -> None:
    app = AppTest.from_string(
        f"""
from pathlib import Path
import polars as pl
import streamlit as st
from autoeda.ui.sql_page import render
tables = {{
    "orders": pl.DataFrame({{"customer_id":[1, 1], "qty":[2, 3]}}),
    "customers": pl.DataFrame({{"customer_id":[1], "region":["서울"]}}),
}}
st.session_state.result = render(tables, Path({str(tmp_path / "app.db")!r}))
""",
        default_timeout=20,
    ).run()
    assert not app.exception
    app.button(key="sql_preview").click().run()
    initial = app.session_state["result"]
    assert not app.exception and initial is None
    app.button(key="sql_use").click().run()
    assert app.session_state["result"][1].height == 2
    app.text_area(key="sql_editor").set_value("SELECT * FROM customers").run()
    assert "sql_result" not in app.session_state
    app.radio(key="sql_mode").set_value("쿼리 만들기").run()
    app.multiselect(key="sql_targets").select("customers").run()
    app.checkbox(key="sql_calc").check().run()
    app.selectbox(key="sql_y").select('"orders"."qty"').run()
    app.selectbox(key="sql_WHERE").select('"customers"."region"').run()
    app.text_input(key="sql_value_WHERE").set_value("서울").run()
    app.multiselect(key="sql_agg").select('SUM("orders"."qty")').run()
    app.multiselect(key="sql_agg").select('AVG(("orders"."customer_id" * "orders"."qty"))').run()
    app.multiselect(key="sql_group").select('"customers"."region"').run()
    app.selectbox(key="sql_HAVING").select('SUM("orders"."qty")').run()
    app.text_input(key="sql_value_HAVING").set_value("5").run()
    app.selectbox(key="sql_sort").select('SUM("orders"."qty")').run()
    app.button(key="sql_preview").click().run()
    assert not app.exception and not app.error
    assert app.session_state["sql_result"].frame.rows() == [("서울", 5, 2.5)]
    app.text_input(key="sql_save_name").set_value("집계").run()
    app.button(key="sql_save").click().run()
    app.button(key="sql_load").click().run()
    assert "GROUP BY" in (app.text_area(key="sql_editor").value or "")


@pytest.mark.parametrize("kind", ["INNER", "LEFT", "RIGHT", "FULL"])
@pytest.mark.parametrize("on", ["USING(k, season)", "ON (b.k = a.k AND (a.season = b.season))"])
def test_compound_join(kind: str, on: str) -> None:
    tables = {
        "t": pl.DataFrame({"k": [1, 1, 1, 2, None], "season": [10, 10, 11, None, 12]}),
        "u": pl.DataFrame({"k": [1, 1, 1, 2, None], "season": [10, 10, 12, None, 12]}).cast(
            {"season": pl.UInt32}
        ),
    }
    result = run_query(tables, f"SELECT * FROM t a {kind} JOIN u b {on}")
    check = result.joins[0]
    assert check.left.columns == check.right.columns == ("k", "season")
    assert check.matched_left == check.matched_right == 2
    assert check.left.nulls == check.right.nulls == 2
    assert check.many_to_many and check.inner_rows == 4
    assert check.output_rows == result.frame.height


def test_compound_type_conflict() -> None:
    tables = {"a": pl.DataFrame({"k": [1], "y": [2020]}), "b": pl.DataFrame({"k": [1], "y": ["2020"]})}
    with pytest.raises(ValueError, match="타입 충돌"):
        run_query(tables, "SELECT * FROM a JOIN b USING (k,y)")


@pytest.mark.parametrize(
    "condition",
    [
        "o.product_id=p.product_id OR o.quantity=p.price",
        "o.product_id=p.product_id AND o.quantity=1",
        "o.product_id=p.product_id AND o.quantity+1=p.price",
        "o.product_id=p.product_id AND c.customer_id=p.price",
        "o.product_id=p.product_id AND p.price=p.product_id",
    ],
)
def test_compound_join_must_connect_only_one_pair(
    tables: dict[str, pl.DataFrame], condition: str
) -> None:
    sql = f"SELECT * FROM orders o JOIN customers c USING(customer_id) JOIN products p ON {condition}"
    with pytest.raises(ValueError):
        run_query(tables, sql)


def test_result_scope_and_lineage(tables: dict[str, pl.DataFrame]) -> None:
    result = run_query(
        tables,
        """
        SELECT o.*, p.product_id AS code, p.price, p.price * o.quantity AS subtotal
        FROM orders o JOIN products p ON o.product_id=p.product_id LIMIT 2 OFFSET 1
    """,
    )
    assert (result.limit, result.offset) == (2, 1)
    assert result.lineage == {
        "customer_id": ("orders", "customer_id"),
        "product_id": ("orders", "product_id"),
        "quantity": ("orders", "quantity"),
        "code": ("products", "product_id"),
        "price": ("products", "price"),
    }
    stars = run_query(tables, "SELECT * FROM orders o JOIN products p ON o.product_id=p.product_id")
    assert stars.lineage["product_id_1"] == ("products", "product_id")
    using = run_query(tables, "SELECT * FROM orders JOIN products USING(product_id)")
    assert "product_id" not in using.lineage and using.lineage["price"] == ("products", "price")
    assert not run_query(tables, "SELECT SUM(quantity) AS quantity FROM orders").lineage
