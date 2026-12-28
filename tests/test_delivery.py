import json
import sys
from pathlib import Path

import polars as pl
import pytest

from autoeda.__main__ import main
from autoeda.loaders import read_csv
from autoeda.loaders.mcp import locate, read_documents
from autoeda.services.pipeline import analyze
from autoeda.settings import configure
from autoeda.visualization.charts import histogram


def test_batch_no_overwrite(monkeypatch, tmp_path):
    output = tmp_path / "out"
    fixture = Path(__file__).parent / "fixtures" / "numeric.csv"
    before = fixture.read_bytes()
    monkeypatch.setattr(
        sys, "argv", ["autoeda", str(fixture), "--formats", "json", "csv", "--output", str(output)]
    )
    main()
    assert (output / "numeric.csv").is_file()
    assert json.loads((output / "numeric.json").read_text(encoding="utf8"))["table"] == "numeric"
    assert fixture.read_bytes() == before
    with pytest.raises(FileExistsError):
        main()


def test_cache_failure_does_not_interrupt(tmp_path):
    block = tmp_path / "file"
    block.write_text("original", encoding="utf8")
    source = read_csv(b"x\n12\n", configure(), cache=block)
    assert source.frame.item() == "12" and "실패" in source.description
    assert block.read_text(encoding="utf8") == "original"


def test_long_tail():
    chart = histogram(pl.Series([1.0] * 100 + [100000.0, None]))
    assert chart.note and chart.selected([{"customdata": [len(chart.fig.data[0].x) - 1]}], 102) == [100]


def test_mcp_month_detail():
    root, _ = locate()
    for kind in ("papers", "filings", "unknown"):
        with pytest.raises(ValueError):
            read_documents(root, kind, year=2022, month=1)
    if not (root / "test.sqlite").exists():
        pytest.skip("MCP 사본이 없습니다.")
    import sqlite3
    from contextlib import closing

    with closing(
        sqlite3.connect((root / "test.sqlite").as_uri() + "?mode=ro&immutable=1", uri=True)
    ) as db:
        for kind in ("news", "patents"):
            month, count = db.execute(
                f"SELECT substr(date,1,7),count(*) FROM {kind} GROUP BY 1 ORDER BY 2 DESC LIMIT 1"
            ).fetchone()
            year, m = map(int, month.split("-"))
            s = read_documents(root, kind, year=year, month=m, full_text=True)
            assert s.frame.height == count and all(v.startswith(month) for v in s.frame["date"])
            t = analyze(s, configure())
            assert "MCP" in t.profiles["title"].reason and t.types["title"] == "text"
            assert t.profiles["date"].invalid == 0
