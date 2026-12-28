"""Cross-check the local MCP statements without exporting financial or identifier records."""

import json
import sqlite3
from collections.abc import Iterator
from pathlib import Path

import polars as pl
import pytest

from autoeda.loaders.finance import finance
from autoeda.loaders.mcp import locate, opened


@pytest.fixture(scope="module")
def db() -> Iterator[sqlite3.Connection]:
    root, _ = locate()
    if not all((root / f).is_file() for f in ("test.sqlite", "companies.sqlite")):
        pytest.skip("로컬 MCP 사본이 없습니다.")
    with opened(root) as connection:
        yield connection


def test_coverage_and_source_units(db: sqlite3.Connection) -> None:
    _, path = locate()
    frame, info = finance(db, path)
    total = db.execute("SELECT count(*) FROM biz.company_finance").fetchone()[0]
    assert (
        info["source_rows"]
        == total
        == sum(info[k] for k in ("rows", "invalid_year", "unmatched_company", "duplicate_rows"))
    )
    assert not {"id", "corp_code", "business_number"}.intersection(frame.columns)
    assert frame.schema["stock_code"] == pl.String and frame.schema["year"] == pl.Int64
    assert frame.select("stock_code", "year").n_unique() == frame.height
    assert frame["stock_code"].str.starts_with("0").any()
    staff = dict(
        ((code, int(year)), float(value))
        for code, year, value in db.execute("""
            SELECT stock_code, base_year, avg_employee_cnt
            FROM biz.company_finance
            WHERE length(base_year)=4 AND base_year NOT GLOB '*[^0-9]*'
              AND avg_employee_cnt IN ('0','1')
        """)
    )
    for code, year, value in frame.select("stock_code", "year", "avg_staff").iter_rows():
        if (code, year) in staff:
            assert value == staff[code, year]
    assert frame.height == sum(info[k] for k in ("verified_rows", "missing_unit", "unverified_unit"))
    for metric, count in info["coverage"].items():
        assert frame[metric].drop_nulls().len() == count
    assert info["rnd_unit_verified"]
    assert frame.filter(pl.col("source_unit").is_null())["rnd_million"].drop_nulls().len() > 0
    # R&D values must agree directly with the million-KRW source field, independent of sales units.
    raw_rnd = {
        (code, int(year)): int(value)
        for code, year, value in db.execute("""
          SELECT f.stock_code, f.base_year, f.rnd_expenses_base
          FROM biz.company_finance f JOIN biz.company_info i USING(stock_code, business_number)
          WHERE length(f.base_year)=4 AND length(i.business_number)=10
            AND i.business_number NOT GLOB '*[^0-9]*' AND f.rnd_expenses_base IS NOT NULL
        """)
        if value.removeprefix("-").isdecimal()
    }
    assert all(
        raw_rnd[code, year] == rnd
        for code, year, rnd in frame.select("stock_code", "year", "rnd_million").drop_nulls().iter_rows()
    )


def test_real_statement_checks(db: sqlite3.Connection) -> None:
    _, path = locate()
    if path is None:
        pytest.skip("로컬 재무 검증 파일이 없습니다.")
    frame, info = finance(db, path)
    assert info["checks_status"] == "loaded"
    matched = failures = 0
    for ref in json.loads(path.read_text(encoding="utf-8-sig")):
        row = frame.filter(stock_code=ref["code"], year=ref["year"], source_unit=ref["unit"])
        if not row.height:
            continue
        matched += 1
        raw = db.execute(
            """
            SELECT sales_base,operating_profit_base,net_profit_base
            FROM biz.company_finance WHERE stock_code=? AND base_year=? AND unit=?
        """,
            (ref["code"], str(ref["year"]), ref["unit"]),
        ).fetchone()
        for key, amount in zip(("sales", "op_profit", "net_profit"), raw, strict=True):
            if key not in ref:
                continue
            actual = int(amount) * int(ref["unit"])
            if abs(actual - ref[key]) > ref["tolerance"]:
                failures += 1
                assert row[f"{key}_million"][0] is None
                assert row[f"{key}_status"][0] == "mismatch"
                if key == "sales":
                    assert not frame.filter(
                        year=ref["year"], source_unit=ref["unit"], unit_status="verified"
                    ).height
            elif row["unit_status"][0] == "verified":
                assert row[f"{key}_million"][0] == round(actual / 1_000_000, 6)
                assert row[f"{key}_status"][0] == "matched"
    assert matched == info["checks_matched"] > 0
    assert failures == info["mismatches"]
    for sales, profit, margin in frame.select(
        "sales_million", "op_profit_million", "margin_pct"
    ).iter_rows():
        if sales and sales > 0 and profit is not None:
            assert margin == round(profit / sales * 100, 2)
        else:
            assert margin is None


def test_missing_or_invalid_checks(db: sqlite3.Connection, tmp_path: Path) -> None:
    missing = tmp_path / "missing.json"
    broken = tmp_path / "broken.json"
    broken.write_text("[{", encoding="utf-8")
    for path, expected in [(None, "missing"), (missing, "missing"), (broken, "invalid")]:
        frame, info = finance(db, path)
        assert info["checks_status"] == expected
        assert info["verified_rows"] == 0
        assert info["coverage"]["rnd_million"] > 0
        for metric in info["coverage"]:
            if metric not in ("rnd_million", "avg_staff"):
                assert frame[metric].null_count() == frame.height
