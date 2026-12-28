"""Explore the vocabulary and source rows behind the offline text analysis."""

import math
import os
from pathlib import Path
from typing import Any

import numpy as np
import plotly.graph_objects as go
import polars as pl
import streamlit as st
from PIL import Image

from autoeda.analyzers.text import MAX_CHARS, TextResult, analyze_text
from autoeda.settings import Settings

GREEN = "#116B5A"


@st.cache_data(max_entries=2, show_spinner="단어와 주제 분석 중입니다.")
def _analyze(series: pl.Series, config: Settings) -> TextResult:
    return analyze_text(series, config)


@st.cache_data(max_entries=3, show_spinner=False)
def _cloud(counts: dict[str, int], seed: int) -> Image.Image:
    from wordcloud import WordCloud

    candidates = [
        Path(os.getenv("WINDIR", "C:/Windows")) / "Fonts" / "malgun.ttf",
        Path("/System/Library/Fonts/AppleSDGothicNeo.ttc"),
        Path("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"),
    ]
    font = next((str(path) for path in candidates if path.is_file()), None)
    return (
        WordCloud(
            width=900,
            height=560,
            background_color="white",
            colormap="viridis",
            font_path=font,
            random_state=seed,
            prefer_horizontal=1,
        )
        .generate_from_frequencies(counts)
        .to_image()
    )


def _plot(fig: go.Figure, key: str) -> list[dict[str, Any]]:
    fig.update_layout(
        height=360, margin=dict(t=15, b=20, l=15, r=15), showlegend=False, clickmode="event+select"
    )
    event: Any = st.plotly_chart(fig, key="text_" + key, on_select="rerun", theme=None)
    return event["selection"]["points"]


def _source(raw: pl.DataFrame, indices: list[int]) -> None:
    st.caption(
        f"해당 원본 행 {len(indices):,}개 중 최대 200개를 표시합니다. 머리글 다음 행이 1번입니다."
    )
    name = "원본 행"
    while name in raw.columns:
        name += "#"
    rows = pl.Series(name, indices[:200], dtype=pl.Int64)
    st.dataframe(pl.DataFrame([rows]).hstack(raw[rows - 1]), hide_index=True)


def _word_rows(points: list[dict[str, Any]], raw: pl.DataFrame, result: TextResult) -> None:
    selected = {p["customdata"][0] for p in points if p.get("customdata")}
    if selected:
        _source(
            raw,
            [i for i, t in zip(result.documents["row_id"], result.tokens) if selected.intersection(t)],
        )


def _network(edges: list[dict[str, Any]], counts: dict[str, int]) -> go.Figure:
    words = list(dict.fromkeys(w for pair in edges for w in (pair["a"], pair["b"])))
    angles = np.linspace(0, 2 * np.pi, len(words), endpoint=False)
    pos = dict(zip(words, zip(np.cos(angles), np.sin(angles))))
    fig = go.Figure()
    for edge in edges:
        (x1, y1), (x2, y2) = pos[edge["a"]], pos[edge["b"]]
        fig.add_scatter(
            x=[x1, x2],
            y=[y1, y2],
            mode="lines",
            line=dict(color="#C7DAD5", width=1 + 4 * edge["documents"] / edges[0]["documents"]),
            hoverinfo="skip",
        )
    fig.add_scatter(
        x=np.cos(angles),
        y=np.sin(angles),
        text=words,
        mode="markers+text",
        textposition=["top center" if x >= 0 else "bottom center" for x in np.sin(angles)],
        marker=dict(
            color=GREEN, size=[12 + 18 * math.sqrt(counts[w] / max(counts.values())) for w in words]
        ),
        customdata=[[w, counts[w]] for w in words],
        hovertemplate="%{text} · %{customdata[1]}회<extra></extra>",
    )
    fig.update_xaxes(visible=False, range=[-1.35, 1.35])
    fig.update_yaxes(visible=False, range=[-1.4, 1.4])
    return fig


def _ranked(data: dict[str, Any], label: str) -> None:
    if data:
        st.dataframe({"표현": list(data), label: list(data.values())}, hide_index=True)
    else:
        st.caption("해당 표현이 없습니다.")


def _documents(result: TextResult, raw: pl.DataFrame) -> None:
    docs = result.documents
    lengths = docs["length"].to_numpy()
    size = max(1, math.ceil((int(lengths.max()) + 1) / 20))
    bins = lengths // size
    starts, counts = np.unique(bins, return_counts=True)
    left, right = st.columns([2, 1])
    with left:
        st.markdown("**문서 길이 분포**")
        labels = [f"{int(i) * size}–{(int(i) + 1) * size - 1}" if size > 1 else str(i) for i in starts]
        chart = go.Figure(
            go.Bar(x=labels, y=counts, marker_color=GREEN, customdata=[[int(i)] for i in starts])
        )
        chart.update_xaxes(title="문자 수", type="category")
        points = _plot(chart, "lengths")
    with right:
        st.markdown("**감성사전 분류**")
        _ranked(result.summary["sentiment"], "문서 수")
        st.caption("단어 점수의 합입니다. 부정 표현과 반어는 반영되지 않으며, 0점은 중립·미판정입니다.")
    if points:
        selected = {p["customdata"][0] for p in points if p.get("customdata")}
        _source(raw, [i for i, b in zip(docs["row_id"], bins) if b in selected])
    st.markdown("**문서별 결과**")
    display = docs.rename(
        {
            "row_id": "원본 행",
            "length": "길이",
            "tokens": "단어 수",
            "score": "감성 점수",
            "sentiment": "감성",
            "clusters": "군집",
            "topics": "주제",
        },
        strict=False,
    )
    st.dataframe(display, hide_index=True)
    row = st.selectbox("유사도 기준 문서 · 원본 행 번호", docs["row_id"].to_list(), key="text_reference")
    matches = result.similar(row)
    st.caption(
        "여러 문서에 흔히 나오는 단어보다 특정 문서에서 두드러지는 단어에 무게를 둡니다. 이런 단어 구성이 비슷한 순서로 최대 10개를 보여 줍니다. 유사도는 1에 가까울수록 높습니다."
    )
    if matches:
        st.dataframe(
            pl.DataFrame(matches).rename({"row_id": "원본 행", "cosine": "유사도"}), hide_index=True
        )
    _source(raw, [row] + [m["row_id"] for m in matches])


def render(series: pl.Series, raw: pl.DataFrame, config: Settings) -> None:
    result = _analyze(series, config)
    summary = result.summary
    st.session_state["text_result"] = summary
    st.caption(
        f"비결측 문서 {summary['available']:,}개 중 {summary['sample']:,}개 분석 · "
        f"{summary['tokenizer']} · 시드 {config.seed} · 불용어 {len(config.stopwords)}개 제외"
    )
    assigned = sum(t["documents"] for t in summary["topics"])
    st.caption(f"사용 가능한 단어 없음 {summary['no_tokens']:,}개 · 실제 주제 배정 {assigned:,}개")
    if summary["truncated"]:
        st.caption(
            f"긴 문서 {summary['truncated']:,}개는 앞 {MAX_CHARS:,}자만 분석합니다. 길이는 원문 기준입니다."
        )
    words = summary["frequencies"]
    if not words:
        st.info("분석할 단어가 없습니다. 원본과 불용어 설정을 확인하세요.")
        return
    a, b, c = st.columns(3)
    a.metric("전체 단어", f"{summary['token_count']:,}")
    b.metric("고유 단어", f"{summary['vocabulary']:,}")
    c.metric("평균 문서 길이", f"{summary['mean_length']:.1f}자")
    vocabulary, network, documents, groups = st.tabs(
        ["단어와 표현", "연관어", "문서와 감성", "주제와 군집"]
    )
    with vocabulary:
        left, right = st.columns(2)
        with left:
            st.markdown("**자주 쓰인 단어**")
            top = list(words)[:14][::-1]
            chart = go.Figure(
                go.Bar(
                    x=[words[w] for w in top],
                    y=top,
                    orientation="h",
                    marker_color=GREEN,
                    customdata=[[w] for w in top],
                )
            )
            chart.update_yaxes(type="category")
            points = _plot(chart, "frequency")
        with right:
            st.markdown("**워드클라우드**")
            try:
                st.image(_cloud(words, config.seed), width="stretch")
            except (OSError, ImportError, ValueError):
                st.info("글꼴 또는 워드클라우드 모듈을 확인하세요.")
        _word_rows(points, raw, result)
        a, b, c = st.columns(3)
        for panel, title, key in (
            (a, "연속 두 단어", "bigrams"),
            (b, "연속 세 단어", "trigrams"),
            (c, "평균 TF-IDF", "tfidf"),
        ):
            with panel:
                st.markdown(f"**{title}**")
                _ranked(summary[key], "가중치" if key == "tfidf" else "빈도")
    with network:
        edges = summary["cooccurrence"]
        st.caption(
            "상위 단어 중 같은 문서에 등장한 횟수로 선 굵기를 표시합니다. 연관도 1은 독립일 때의 기대 빈도입니다."
        )
        if edges:
            _word_rows(_plot(_network(edges, words), "network"), raw, result)
            st.dataframe(
                pl.DataFrame(edges).rename(
                    {"a": "단어 1", "b": "단어 2", "documents": "동시 등장 문서", "lift": "연관도"}
                ),
                hide_index=True,
            )
        else:
            st.info("같은 문서에 함께 등장한 단어 쌍이 없습니다.")
    with documents:
        _documents(result, raw)
    with groups:
        st.caption(
            "자주 나온 단어 최대 5,000개를 사용합니다. 주제 분석(LDA)은 문서마다 가장 어울리는 주제를 하나 고릅니다. 군집 분석(K-평균)은 특징적인 단어가 비슷한 문서를 묶습니다."
        )
        if not summary["topics"]:
            st.info("서로 다른 단어 구성을 가진 문서가 두 개 이상 필요합니다.")
        for key, title in (("topics", "LDA 주제"), ("clusters", "K-평균 군집")):
            if summary[key]:
                st.markdown(f"**{title}**")
                st.dataframe(
                    [
                        {
                            "번호": r["number"],
                            "문서 수": r["documents"],
                            "대표 단어": ", ".join(r["words"]),
                        }
                        for r in summary[key]
                    ],
                    hide_index=True,
                )
