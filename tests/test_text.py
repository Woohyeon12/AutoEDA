import json

import polars as pl
import pytest
from streamlit.testing.v1 import AppTest

from autoeda.analyzers import text
from autoeda.settings import configure


def test_english_topics_similarity_and_sentiment() -> None:
    series = pl.Series(
        "review", ["the GREAT red pen", None, "great red pen", "bad black box", "and", "green lid"]
    )
    result = text.analyze_text(series, configure())
    data = result.summary
    assert data["available"] == data["sample"] == 5 and data["column"] == "review"
    assert (
        data["frequencies"]["great"]
        == data["bigrams"]["great red"]
        == data["trigrams"]["great red pen"]
        == 2
    )
    assert data["no_tokens"] == 1
    assert "and" not in data["tfidf"] and "red" in data["tfidf"]
    assert data["sentiment"] == {"긍정": 2, "부정": 1, "중립·미판정": 2}
    assert result.similar(1) == [{"row_id": 3, "cosine": 1.0}]
    assert data["cooccurrence"][0]["documents"] == 2 and data["cooccurrence"][0]["lift"] == 2.5
    for key in ("topics", "clusters"):
        assert sum(g["documents"] for g in data[key]) == 4
        assert result.documents[key].null_count() == 1
    json.dumps(data, allow_nan=False)


def test_korean_kiwi_and_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
    s = pl.Series("리뷰", ["배송이 빠르고 좋아요", "배송이 느리고 나쁘다"])
    result = text.analyze_text(s, configure())
    assert "Kiwi" in result.summary["tokenizer"] and result.summary["frequencies"]["배송"] == 2
    assert result.documents["score"].to_list() == [2, -2]

    def missing() -> None:
        raise ImportError

    monkeypatch.setattr(text, "_kiwi", missing)
    fallback = text.analyze_text(s, configure())
    assert "실패" in fallback.summary["tokenizer"] and fallback.summary["frequencies"]["배송이"] == 2


def test_sparse_empty_repeated_long_and_sampled() -> None:
    cfg = configure().model_copy(update={"max_documents": 3})
    empty = text.analyze_text(pl.Series([None, "the", "!!"]), cfg)
    assert empty.similar(2) == [] and empty.summary["token_count"] == 0
    long = pl.Series(["great " * 800] * 12)
    a = text.analyze_text(long, cfg)
    b = text.analyze_text(long, cfg)
    assert a.documents.equals(b.documents) and a.summary["sample"] == a.summary["truncated"] == 3
    assert a.summary["mean_length"] == 4800 and a.summary["clusters"] == []


def test_streamlit_text_page() -> None:
    app = AppTest.from_string("""
import polars as pl
from autoeda.settings import configure
from autoeda.ui.text_page import render
df = pl.DataFrame({"memo":["great book", None, "great book", "bad food"]})
render(df["memo"], df, configure())
""").run(timeout=30)
    assert not app.exception
    assert app.session_state["text_result"]["sample"] == 3
    app.selectbox(key="text_reference").select(4).run(timeout=30)
    assert not app.exception
    source = next(t.value for t in app.dataframe if "memo" in t.value.columns)
    assert source["원본 행"].tolist() == [4] and source["memo"].tolist() == ["bad food"]
