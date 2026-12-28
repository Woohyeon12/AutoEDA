from datetime import datetime
from pathlib import Path

import polars as pl
import pytest

from autoeda.loaders import read_csv
from autoeda.profiling import profile
from autoeda.settings import configure
from autoeda.ui.overview import observation_range


def test_missing_markers_as_codes_survive_cache(tmp_path: Path) -> None:
    data = b"region,itemCode,amount,other_code\nAA,ABC,5,AA\nBB,BCD,2,BB\nCC,CDE,3,CC\nNA,NAN,NA,NA\n,,4,NaN\n"
    for _ in range(2):
        source = read_csv(data, configure(), cache=tmp_path)
        assert source.literal_columns == {"region", "itemCode"}
        clean, _ = profile(source.frame, literal_columns=source.literal_columns)
        assert clean.row(3) == ("NA", "NAN", None, None)
        assert clean.row(4)[:2] == (None, None)


def test_degree_sign_and_korean_csv_headers() -> None:
    settings = configure()
    for text, encoding in [
        ("temp(°C),temp(°F)", "cp1252"),
        ("온도,풍속", "cp949"),
        ("캜test,B", "cp949"),
    ]:
        assert read_csv((text + "\n1,2\n").encode(encoding), settings).frame.columns == text.split(",")


@pytest.mark.parametrize(
    ("example", "expected"), [("31/01/2024", datetime(2024, 3, 4)), ("01/31/2024", datetime(2024, 4, 3))]
)
def test_slash_dates_require_calendar_evidence(example: str, expected: datetime) -> None:
    clean, profiles = profile(pl.DataFrame({"Date": [example, "04/03/2024", "31/02/2024"]}))
    assert clean["Date"].to_list() == [datetime(2024, 1, 31), expected, None]
    assert profiles["Date"].invalid == 1


@pytest.mark.parametrize("other", ["01/02/2024", "31/02/2024", "13/02/2024"])
def test_no_guess_with_ambiguous_invalid_or_conflicting_date_evidence(other: str) -> None:
    rows = ["03/04/2024", other]
    if other == "13/02/2024":
        rows.append("02/13/2024")
    clean, profiles = profile(pl.DataFrame({"Date": rows}))
    assert profiles["Date"].semantic == "unknown"
    assert clean["Date"].to_list() == rows


@pytest.mark.parametrize("last", ["1.5", "1e-3"])
def test_rare_non_integer_value_is_retained_unless_overridden(last: str) -> None:
    data = pl.DataFrame({"measure": [str(i) for i in range(235)] + [last]})
    clean, p = profile(data, sample_size=20)
    assert clean["measure"][-1] == float(last)
    assert not p["measure"].invalid
    _, forced = profile(data, sample_size=20, overrides={"measure": "discrete"})
    assert forced["measure"].invalid == 1


def test_observation_gaps_only_count_dated_rows() -> None:
    dates = pl.Series([None, 5, 3, 2, 1, 4, 6])
    note = observation_range(dates, pl.Series([None, 4, None, 3, None, None, None]))
    assert "첫 관측 전 1개, 기간 안 2개, 마지막 관측 후 1개" in note
    assert not observation_range(dates, pl.Series([None] * len(dates)))
    assert not observation_range(dates, dates)
