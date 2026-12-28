"""Opt-in by presence of the local MCP corpus. Compare with independent read-only SQL."""

import sqlite3
from collections import defaultdict
from contextlib import closing
from pathlib import Path

import polars as pl
import pytest


@pytest.fixture(scope="module")
def mcp() -> tuple[Path, dict[str, pl.DataFrame]]:
    from autoeda.loaders.mcp import locate, snapshot

    try:
        root, checks = locate()
    except FileNotFoundError:
        pytest.skip("로컬 MCP 데이터가 없습니다.")
    if not root or not all((root / name).is_file() for name in ("test.sqlite", "companies.sqlite")):
        pytest.skip("로컬 MCP 데이터가 없습니다.")
    sources, _ = snapshot(root, checks)
    return root, {k: s.frame for k, s in sources.items()}


def _open(root: Path, name: str) -> sqlite3.Connection:
    return sqlite3.connect((root / name).as_uri() + "?mode=ro", uri=True)


def test_corpus_periods(mcp: tuple[Path, dict[str, pl.DataFrame]]) -> None:
    root, tables = mcp
    with closing(_open(root, "test.sqlite")) as db:
        for table, key, width in [("monthly", "month", 7), ("annual", "year", 4)]:
            frame = tables[table]
            assert frame[key].n_unique() == frame.height
            if key == "month":
                assert all(str(month)[8:10] == "01" for month in frame[key])
            for raw, id_col, period, metric in [
                ("news", "uid", "date", "news_count"),
                ("patents", "number", "date", "patent_count"),
                ("papers", "cn", "year", "paper_count"),
            ]:
                if key == "month" and raw == "papers":
                    continue
                sql = f"SELECT substr({period},1,?),count(DISTINCT {id_col}) FROM {raw} GROUP BY 1"
                expected = dict(db.execute(sql, (width,)))
                actual = {str(p)[:width]: int(n) for p, n in frame.select(key, metric).iter_rows() if n}
                assert actual == expected


def test_registered_company_counts(mcp: tuple[Path, dict[str, pl.DataFrame]]) -> None:
    root, tables = mcp
    counts: dict[tuple[str, int], list[int]] = defaultdict(lambda: [0, 0, 0])
    with closing(_open(root, "test.sqlite")) as db:
        for code, year, n in db.execute(
            "SELECT code,year,count(DISTINCT number) FROM filings GROUP BY code,year"
        ):
            counts[code, year][0] = n
    with closing(_open(root, "companies.sqlite")) as db:
        registered = {row[0] for row in db.execute("SELECT stock_code FROM company_info")}
        assert len(registered) == tables["companies"].height
        assert set(tables["companies"]["stock_code"]) == registered
        for code, year, kind, n in db.execute(
            "SELECT code,year,kind,count(DISTINCT doc) FROM document_link "
            "WHERE kind IN ('news','paper') GROUP BY code,year,kind"
        ):
            counts[code, year][1 if kind == "news" else 2] = n
        for name, raw in [("finance", "company_finance"), ("tech", "company_tech_info")]:
            keys = db.execute(f"""SELECT t.stock_code, CAST(t.base_year AS INTEGER), t.business_number
                 FROM {raw} t WHERE EXISTS(SELECT 1 FROM company_info i WHERE
                 i.stock_code=t.stock_code AND i.business_number=t.business_number AND i.business_number<>'')
                 AND t.base_year GLOB '[12][0-9][0-9][0-9]' GROUP BY 1,2 HAVING count(*)=1""")
            eligible = {
                (code, year)
                for code, year, business in keys
                if name == "tech"
                or (
                    1900 <= year <= 2100
                    and len(code) == 6
                    and code.isalnum()
                    and len(business) == 10
                    and business.isdecimal()
                )
            }
            assert len(eligible) == tables[name].height
            assert set(tables[name].select("stock_code", "year").iter_rows()) == eligible
    actual = tables["company_year"].select(
        "stock_code", "year", "filing_count", "news_count", "paper_count"
    )
    assert len(counts) == actual.height
    assert len(counts) == actual.select("stock_code", "year").n_unique()
    for code, year, *numbers in actual.iter_rows():
        assert [int(v or 0) for v in numbers] == counts[code, int(year)]


@pytest.mark.parametrize(
    ("kind", "period", "id_col"),
    [("news", "date", "uid"), ("patents", "date", "number"), ("papers", "year", "cn")],
)
def test_document_headers(
    mcp: tuple[Path, dict[str, pl.DataFrame]], kind: str, period: str, id_col: str
) -> None:
    from autoeda.loaders.mcp import read_documents

    root, _ = mcp
    with closing(_open(root, "test.sqlite")) as db:
        year, expected = db.execute(
            f"SELECT substr({period},1,4),count(DISTINCT {id_col}) "
            f"FROM {kind} GROUP BY 1 ORDER BY 2,1 LIMIT 1"
        ).fetchone()
    frame = read_documents(root, kind, year=int(year), full_text=False).frame
    assert frame.height == expected
    assert "title" in frame.columns
    assert not {"body", "abstract", "solution"}.intersection(frame.columns)
