from dataclasses import replace
from datetime import datetime

import polars as pl
import pytest

from autoeda.analyzers.values import unpack
from autoeda.loaders import derived, read_csv
from autoeda.profiling import profile
from autoeda.quality import assess, missing_mask
from autoeda.routing.literals import structured
from autoeda.services.pipeline import run
from autoeda.settings import configure


def test_empty_collections_and_text_share_the_same_missing_mask() -> None:
    blank = ["[]", " [ ] ", "['']", '["  "]', "[null]", "[None, '']", r'[[null], ["\t"]]']
    present = ["[0]", "[False]", "[false]", "['0']", "['tag']", "[] 목록", "[안내]", "['', 'X']"]
    raw = pl.DataFrame({"description": blank + present})
    original = raw.clone()
    clean, p = profile(raw, overrides={"description": "text"})
    q = assess(raw, clean, p)
    assert raw.equals(original)
    assert clean["description"].to_list() == [None] * len(blank) + present
    assert p["description"].missing == q["missing"]["description"]["empty_list"] == len(blank)
    assert p["description"].invalid == 0
    assert missing_mask(raw)["description"].to_list() == [True] * len(blank) + [False] * len(present)
    assert q["missing_patterns"] == [{"columns": ["description"], "rows": len(blank)}]


def test_csv_and_native_lists_keep_row_ids_and_nonempty_values() -> None:
    config = configure()
    csv = read_csv(
        b"""items,group
"['A, B', 'C']",alpha
[],beta
"[0, False, None]",alpha
[''],beta
""",
        config,
    )
    native = derived(pl.DataFrame({"items": [[], [None], [0], [1]]}), "SQL")
    tables = run({"csv": csv, "native": native}, config)
    for t in tables.values():
        assert t.types["items"] == "list"
        assert t.profiles["items"].missing == 2 and t.profiles["items"].invalid == 0
        assert t.results["items"].metrics["types"] == {"list": 2}
    assert unpack(tables["csv"].clean["items"], "list").rows() == [
        (1, "A, B", 2),
        (1, "C", 2),
        (3, "0", 3),
        (3, "False", 3),
        (3, None, 3),
    ]
    assert unpack(tables["native"].clean["items"], "list").rows() == [(3, "0", 1), (4, "1", 1)]


def test_free_text_and_unsupported_expressions_are_not_evaluated() -> None:
    texts = ["[warning]", "['tag']", "notes []", "[1 + 2]", "[len('x')]", "['" + "x" * 17000 + "']"]
    raw = pl.DataFrame({"comment": texts})
    clean, p = profile(raw)
    assert p["comment"].semantic == "text" and raw.equals(clean)
    assert all(structured(v) is None for v in texts[3:])
    assert structured("[" * 2000 + "]" * 2000) is None
    assert structured('["' + "x" * 1_048_576 + '"]') is None


def test_percent_changes_and_bounds_are_distinct() -> None:
    rates = ["-12%", "130%", "40%"]
    raw = pl.DataFrame(
        {
            "change_pct": rates,
            "marketShareChangePct": rates,
            "증감률": rates,
            "시장점유율": rates,
            "probability_pct": [-2.5, 105.0, 23.0],
            "latitude": [-90, 90, 91],
            "longitude": [180, -181, 360],
        }
    )
    clean, p = profile(raw)
    for name in ["change_pct", "marketShareChangePct", "증감률"]:
        assert p[name].invalid == 0 and clean[name].to_list() == [-12, 130, 40]
    issues = assess(raw, clean, p)["issues"]
    assert {i["column"]: i["count"] for i in issues if i["code"] == "invalid_range"} == {
        "시장점유율": 2,
        "probability_pct": 2,
        "latitude": 1,
        "longitude": 2,
    }
    assert clean["latitude"].to_list() == [-90, 90, None]


def test_currency_units_checked_outside_the_sample() -> None:
    raw = pl.DataFrame(
        {"fee": ["$1", "USD 2", "3 usd", "₩500"], "price": ["1원", "₩2", "3 KRW", "KRW 4"]}
    )
    config = configure().model_copy(update={"sample_size": 1})
    table = run({"t": derived(raw, "SQL")}, config)["t"]
    assert table.types == {"fee": "mixed", "price": "currency"}
    assert table.clean["fee"].equals(raw["fee"]) and "mean" not in table.results["fee"].metrics
    assert table.results["price"].metrics["sum"] == 10
    assert any(i["code"] == "mixed_currency" for i in table.quality["issues"])


def test_invalid_missing_and_integrity_counts_are_independent() -> None:
    raw = pl.DataFrame({"lat": ["95", "1.5", None, "bad", "[]"]})
    clean, p = profile(raw)
    q = assess(raw, clean, p, integrity=60, integrity_violations=2)
    assert clean["lat"].to_list() == [None, 1.5, None, None, None]
    assert p["lat"].missing == p["lat"].invalid == 2
    assert q["components"]["completeness"] == 60
    assert q["components"]["validity"] == pytest.approx(100 / 3)
    assert {i["code"]: i["count"] for i in q["issues"]} == {
        "invalid_range": 1,
        "type_mismatch": 1,
        "missing": 2,
        "broken_reference": 2,
    }
    with pytest.raises(ValueError):
        assess(raw, clean, p, integrity=60, integrity_violations=0)
    with pytest.raises(ValueError):
        assess(raw, clean, {"lat": replace(p["lat"], invalid=1)})
    with pytest.raises(ValueError):
        assess(raw.fill_null("0"), clean, p)


def test_calendar_month_and_explicit_time_input() -> None:
    raw = pl.DataFrame(
        {
            "period": ["2024-02", "2024-11", "2024-13"],
            "date": ["2024-02-29", "2024-11-25", "2024-11-31"],
            "clock": ["1970-01-01 13:00:05", "1970-01-01T20:15", "09:30"],
        }
    )
    clean, p = profile(raw, overrides={"clock": "time"})
    assert p["period"].semantic == "datetime"
    assert clean["period"].to_list() == [datetime(2024, 2, 1), datetime(2024, 11, 1), None]
    assert clean["date"].to_list() == [datetime(2024, 2, 29), datetime(2024, 11, 25), None]
    assert p["clock"].invalid == 0 and clean["clock"][0] == datetime(1970, 1, 1, 13, 0, 5)
