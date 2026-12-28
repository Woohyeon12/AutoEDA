"""Known answers for import, routing, history, chart drill-downs and local reports."""

import csv
import html
import io
import json
from datetime import date, datetime
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import polars as pl
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from PIL import Image
from pydantic import ValidationError

from autoeda import __version__
from autoeda.analyzers.values import frequency, structured, suggestions, unpack
from autoeda.loaders import Source, check_size, derived, fresh, image_folder, read_csv
from autoeda.reporting import export, safe_json
from autoeda.services.pipeline import analyze, run
from autoeda.services.store import History
from autoeda.settings import Settings, configure, home
from autoeda.visualization.charts import build, timeline
from autoeda.visualization.recommender import recommend

DATA = Path(__file__).parent / "fixtures"
CONFIG = configure()


def source(stem: str, folder: Path | None = None) -> Source:
    return read_csv((DATA / f"{stem}.csv").read_bytes(), CONFIG, folder=folder)


def test_home_and_settings(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("AUTOEDA_HOME", str(tmp_path / "private"))
    assert home().is_dir() and home().parent == tmp_path
    values = CONFIG.model_dump()
    for changes in (
        {"thresholds": [0.9, 0.9, 0.7]},
        {"chart_weights": [1.0] * 5},
        {"weights": {"other": 0.1}},
        {"rare_pct": np.nan},
        {"unsupported": True},
    ):
        with pytest.raises(ValidationError):
            Settings.model_validate(values | changes)


@pytest.mark.parametrize("codec", ["utf-8", "utf-8-sig", "cp949"])
def test_csv_encoding_and_cache(codec: str, tmp_path_factory: pytest.TempPathFactory) -> None:
    # Keep the digest-based filename below MAX_PATH on Windows under long temporary roots.
    tmp_path = tmp_path_factory.mktemp("csv")
    raw = (DATA / "korean_text.csv").read_text(encoding="utf8").encode(codec)
    parsed = read_csv(raw, CONFIG, cache=tmp_path)
    assert parsed.frame.shape == (3, 1)
    assert parsed.frame.item(0, 0) == "가격은 좋지만, 배송이 느려요"
    assert parsed.frame.item(2, 0) == '제품은 "보통"입니다'
    cached = read_csv(raw, CONFIG, cache=tmp_path)
    assert "캐시" in cached.description and parsed.frame.equals(cached.frame)
    next(tmp_path.glob("*.parquet")).write_bytes(b"bad cache")
    restored = read_csv(raw, CONFIG, cache=tmp_path)
    assert restored.digest == parsed.digest and restored.frame.equals(parsed.frame)


def test_bad_csv_and_resource_limits(monkeypatch: pytest.MonkeyPatch) -> None:
    for raw in [b"", b"x\0y", b"\xff", (DATA / "broken.csv").read_bytes()]:
        with pytest.raises(ValueError):
            read_csv(raw, CONFIG)
    with pytest.raises(ValueError):
        read_csv(b"a,b\n1,2\n", CONFIG.model_copy(update={"max_columns": 1}))
    with pytest.raises(ValueError):
        check_size(CONFIG.max_upload_mb * 1024**2 + 1, CONFIG)
    monkeypatch.setattr("autoeda.loaders.psutil.virtual_memory", lambda: SimpleNamespace(available=64))
    with pytest.raises(ValueError):
        read_csv(b"x\n12345\n", CONFIG)


def test_headers_and_empty_table() -> None:
    data = read_csv(b"col;col;;column\n1;02;3;4\n", CONFIG)
    assert data.frame.width == 4 and "" not in data.frame.columns
    assert data.frame.row(0) == ("1", "02", "3", "4")
    assert fresh("new_column", data.frame.columns) == "new_column"
    assert fresh("column", {"column", "column_2"}) == "column_3"
    table = run({"t": read_csv(b"amount\n", CONFIG)}, CONFIG)["t"]
    assert table.types["amount"] == "empty"
    assert table.quality["score"] is None and table.missing_rate == 0


def test_image_folder(tmp_path: Path) -> None:
    with pytest.raises(ValueError):
        image_folder(tmp_path, 1)
    folder = tmp_path / "images"
    folder.mkdir()
    Image.new("RGB", (3, 2), "blue").save(folder / "sample.png")
    (folder / "ignore.txt").touch()
    assert image_folder(tmp_path, 1).frame.item() == "images/sample.png"
    table = analyze(source("images", tmp_path), CONFIG)
    assert table.profiles["image_path"].missing_files == 1
    (folder / "more.gif").touch()
    with pytest.raises(ValueError):
        image_folder(tmp_path, 1)


def test_ten_thousand_by_twenty(tmp_path: Path) -> None:
    path = tmp_path / "large.csv"
    pl.DataFrame({f"v{i}": range(10000) for i in range(20)}).write_csv(path)
    table = analyze(read_csv(path.read_bytes(), CONFIG), CONFIG)
    assert table.raw.shape == (10_000, 20)
    assert all(r.metrics["mean"] == 4999.5 for r in table.results.values())


def test_history_drift_and_references(tmp_path: Path) -> None:
    history = History(tmp_path / "history.db")
    data = {name: source(name) for name in ("orders", "customers", "products")}
    assert history.previous("orders") is None
    orders = run(data, CONFIG, history=history)["orders"]
    assert orders.quality["components"]["integrity"] == pytest.approx(87.5)
    assert any(x["code"] == "broken_reference" for x in orders.quality["issues"])
    assert history.previous("orders") == orders.types
    features = orders.profiles["quantity"].features
    history.correct(features, "categorical")
    history.correct(features, "continuous")
    assert history.feedback() == [(features, "continuous")]
    changed = run(data, CONFIG, history=history, overrides={"orders": {"quantity": "continuous"}})
    assert changed["orders"].types["quantity"] == "continuous"
    assert any(i["code"] == "schema_drift" for i in changed["orders"].quality["issues"])
    recent = history.recent()
    assert len(recent) == 6 and recent[0]["version"] == __version__
    assert recent[0]["hash"] == data["products"].digest[:12]
    assert b"C001" not in history.path.read_bytes()


def test_basic_summaries_and_fallback() -> None:
    table = analyze(source("numeric"), CONFIG)
    assert table.results["price"].metrics["median"] == 16500
    assert table.missing_rate == 0.1 and table.outliers == 1
    assert table.raw["price"][3] == "950000"
    broken = Mock(side_effect=ValueError("failed"))
    fallback = analyze(source("numeric"), CONFIG, registry={"discrete": broken})
    result = fallback.results["quantity"]
    assert result.metrics["count"] == 5 and result.warnings and not result.charts
    missing = analyze(source("missing"), CONFIG)
    assert missing.missing_rate == 0.4 and not missing.results["empty"].charts
    assert missing.results["constant"].metrics["unique"] == 1
    dates = analyze(source("datetime"), CONFIG)
    assert dates.results["date"].metrics["distinct_dates"] == 2
    assert all(r.metrics["invalid"] == 1 and r.warnings for r in dates.results.values())
    nonfinite = analyze(read_csv(b"amount\n1\nInf\nNaN\n2\n", CONFIG), CONFIG)
    assert nonfinite.results["amount"].metrics["mean"] == 1.5


def test_nested_data_and_form_variants() -> None:
    table = analyze(source("mixed"), CONFIG)
    assert table.clean["id"].to_list() == ["0012", "0013", "0012"]
    assert table.results["id"].metrics["duplicates"] == 1
    assert table.types["field"] == "mixed"
    assert table.results["payload"].metrics["types"] == {"dict": 3}
    assert unpack(table.clean["payload"], "json")["field.k"].to_list() == ["1", "[1, 2]", None]
    assert unpack(table.clean["items"], "list").rows() == [(1, "1", 2), (1, "2", 2), (3, "3", 1)]
    bad = pl.Series(["bad", None])
    assert unpack(bad, "json").is_empty() and structured(bad, CONFIG)["types"] == {"str": 1}
    with pytest.raises(ValueError):
        unpack(pl.Series([json.dumps(dict.fromkeys(range(513), 0))]), "json")
    with pytest.raises(ValueError):
        unpack(pl.Series([json.dumps([0] * 100_001)]), "list")
    variants = pl.Series([" Seoul ", "ＳＥＯＵＬ", "서울", "서울특별시", "-"])
    assert [m["유사도"] for m in suggestions(variants)] == [100.0, 57.1]
    assert variants.n_unique() == 5


@settings(max_examples=30, deadline=None)
@given(st.lists(st.sampled_from(["A", "B", "C", "기타", "기타*", None]), min_size=1, max_size=80))
def test_frequency_conserves_counts(values: list[str | None]) -> None:
    result = frequency(pl.Series(values, dtype=pl.String), 3)
    assert result["count"].sum() == len(values) - values.count(None)
    assert result["value"].n_unique() == result.height <= 4
    if result.height:
        assert result["cumulative"][-1] == pytest.approx(100)
        assert result["percent"].sum() == pytest.approx(100)


def test_category_drill_down() -> None:
    config = CONFIG.model_copy(update={"top_n": 3})
    table = analyze(source("categorical"), config)
    for kind in ("bar", "tree", "stack", "pareto"):
        chart = build(table.clean["category"], kind, config)
        assert chart.selected([{"customdata": ["A"]}], 6) == [1, 2]
        assert chart.selected([{"customdata": ["기타*"]}], 6) == [0, 5]
        assert not chart.selected([], 6)
    repeated = build(source("mixed").frame["id"], "duplicates", config)
    assert repeated.selected([{"customdata": ["중복 그룹"]}], 3) == [0, 2]
    text = analyze(source("korean_text"), config)
    lengths = build(text.clean["review"], "length", config)
    assert sum(lengths.fig.data[0].y) == 3


def test_numeric_drill_down_and_rank() -> None:
    config = CONFIG.model_copy(update={"max_points": 50})
    series = pl.Series("amount", [*range(100), None])
    metrics = {"total": 101, "unique": 100, "invalid": 0, "missing": 1, "count": 100, "std": 29.0}
    options = recommend("continuous", metrics, config)
    assert {o["chart"] for o in options} == {"box", "histogram", "ecdf", "qq", "violin", "kde"}
    scores = [o["score"] for o in options]
    assert scores == sorted(scores, reverse=True) and all(0 <= s <= 100 for s in scores)
    for kind in ("ecdf", "qq", "violin"):
        chart = build(series, kind, config)
        assert len(chart.fig.data[0].customdata) == 50 and chart.note
        assert chart.selected([{"customdata": [99]}, {"customdata": [-1]}, {}], 101) == [99]
    assert len(build(series, "kde", config).fig.data[0].x) == 128
    hist = build(series, "histogram", config)
    assert sum(hist.fig.data[0].y) == 100
    assert hist.selected([{"customdata": [9]}], 101) == list(range(90, 100))
    outliers = analyze(source("outlier"), config)
    box = build(outliers.clean["amount"], "box", config)
    assert box.selected([{"customdata": box.fig.data[-1].customdata[0]}], 7) == [6]
    assert any(item["chart"] == "stack" for item in recommend("boolean", metrics, config))
    assert not recommend("unknown", metrics, config)


def test_temporal_drill_down() -> None:
    dates = analyze(source("datetime"), CONFIG).clean
    calendar = build(dates["date"], "calendar", CONFIG)
    assert calendar.selected([{"customdata": ["2024-02-29"]}], 4) == [0, 1]
    assert build(dates["time"], "hour", CONFIG).fig.data[0].x == ("9", "12", "18")
    monthly = build(dates["date"], "timeline", CONFIG)
    assert monthly.fig.data[0].x == ("2024-02-01", "2025-12-01")
    amounts = timeline(dates["date"], measure=pl.Series([1, 4, 6, 7]), op="sum")
    assert amounts.fig.data[0].y == (5, 7)
    means = timeline(dates["date"], measure=pl.Series([10, None, 6, 7]), op="mean")
    assert means.fig.data[0].y == (10, 7)
    assert means.selected([{"customdata": ["2024-02-29"]}], 4) == [0]


def test_report_escaping_and_sensitive_columns() -> None:
    sentinel = "private-token-8765"
    markup = '</script><div data-test="untrusted">'
    formula = " =1+2"
    frame = pl.DataFrame(
        {
            "id": [sentinel, "another-private-id"],
            "review": [sentinel, "두 번째 문장"],
            "category": [markup, "일반"],
            formula: [1, 2],
            "amount": [2.5, 3.5],
            "date": [date(2024, 1, 1), date(2024, 1, 2)],
        }
    )
    table = run({"input": derived(frame, markup)}, CONFIG)["input"]
    page = export("html", markup, table, CONFIG).decode()
    assert html.escape(markup) in page and markup not in page
    assert "default-src 'none'" in page and "<script src=" not in page
    assert 'Plotly.newPlot("c0"' in page and 'Plotly.newPlot("c4"' not in page
    csv_text = export("csv", "input", table, CONFIG).decode("utf-8-sig")
    rows = list(csv.DictReader(io.StringIO(csv_text)))
    assert rows[3]["열 이름"] == "'" + formula
    payload = export("json", "input", table, CONFIG, {"values": np.array([np.inf, np.nan])}).decode()
    report = json.loads(payload)
    assert report["additional"]["values"] == [None, None]
    assert report["shape"] == [2, 6] and report["app"] == __version__
    assert report["fingerprint"] == table.source.digest
    assert all(sentinel not in text for text in (page, csv_text, payload))
    assert safe_json(pl.DataFrame({"v": [datetime(2025, 1, 2)]})) == [{"v": "2025-01-02T00:00:00"}]
    with pytest.raises(ValueError):
        export("unsupported", "t", table, CONFIG)
