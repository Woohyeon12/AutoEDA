"""Each interactive point carries either a record ID or a grouping key."""

from dataclasses import dataclass
from typing import Any

import numpy as np
import plotly.graph_objects as go
import polars as pl

from autoeda.analyzers.values import frequency, period
from autoeda.statistics import describe
from autoeda.temporal import has_gaps, is_year

TEAL = "#116B5A"
ACCENT = "#E48152"
COLORS = [TEAL, "#3D9583", "#86BDAB", "#3C698F", "#90ADC4", "#D6AD64", ACCENT, "#9D84A9"]
LABELS = {
    "bar": "빈도",
    "pareto": "빈도와 누적 비중 · 파레토",
    "tree": "트리맵",
    "stack": "구성비",
    "duplicates": "중복 여부",
    "histogram": "구간별 개수 · 히스토그램",
    "box": "가운데 값과 퍼진 범위 · 상자 그림",
    "ecdf": "해당 값 이하의 비율 · 누적분포",
    "qq": "정규분포와 비교 · Q–Q",
    "violin": "값이 몰린 구간을 폭으로 표시 · 바이올린",
    "kde": "값이 몰린 정도를 곡선으로 표시 · 밀도",
    "timeline": "기간별 추이",
    "calendar": "달력 히트맵",
    "hour": "시간대별 빈도",
    "length": "문자 수 분포",
}


def style(fig: go.Figure, height=294):
    fig.update_layout(
        template="plotly_white",
        height=height,
        margin=dict(l=8, r=12, t=14, b=8),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        colorway=COLORS,
        font=dict(family="Malgun Gothic, Arial, sans-serif", size=12, color="#39535A"),
        hoverlabel=dict(bgcolor="#173D39", font_color="white"),
        showlegend=False,
        clickmode="event+select",
        bargap=0.25,
        separators=".,",
    )
    fig.update_xaxes(showgrid=False, automargin=True, zeroline=False)
    fig.update_yaxes(gridcolor="#E7EEEA", automargin=True, zeroline=False)
    return fig


@dataclass
class Chart:
    fig: go.Figure
    groups: pl.Series | None = None
    note: str = ""

    def selected(self, points: list[dict[str, Any]], n: int) -> list[int]:
        keys = [p["customdata"][0] for p in points if p.get("customdata")]
        if self.groups is not None:
            return self.groups.is_in(keys).arg_true().to_list() if keys else []
        return sorted({i for i in keys if isinstance(i, int) and 0 <= i < n})


def bars(series, config, chart="bar"):
    tab = frequency(series, config.top_n)
    groups = series.cast(pl.String)
    values = tab["value"].to_list()
    if len(tab) > config.top_n:
        groups = groups.set((~groups.is_in(values[:-1])).fill_null(False), values[-1])
    counts = tab["count"].to_list()
    keys = [[s] for s in values]
    fig = go.Figure()
    if chart == "tree":
        fig.add_treemap(
            labels=values,
            values=counts,
            parents=[""] * len(tab),
            customdata=keys,
            marker_colors=(COLORS * 15)[: len(tab)],
            textinfo="label+percent root",
        )
    elif chart == "stack":
        for name, num, key in zip(values, counts, keys):
            fig.add_bar(x=[num], y=["비율"], orientation="h", text=[name], customdata=[key])
        fig.update_layout(barmode="stack", barnorm="percent")
    elif chart == "pareto":
        fig.add_bar(x=values, y=counts, customdata=keys)
        fig.add_scatter(
            x=values,
            y=tab["cumulative"].to_list(),
            yaxis="y2",
            line_color=ACCENT,
            mode="lines+markers",
            customdata=keys,
        )
        fig.update_layout(
            yaxis2=dict(overlaying="y", side="right", range=[0, 105], ticksuffix="%", showgrid=False)
        )
        fig.update_xaxes(type="category")
    else:
        fig.add_bar(
            y=values,
            x=counts,
            customdata=keys,
            orientation="h",
            texttemplate="%{x:,}",
            marker_color=[TEAL] + ["#78B6A7"] * max(0, len(tab) - 1),
            textposition="outside",
            cliponaxis=False,
        )
        fig.update_yaxes(type="category", autorange="reversed")
        fig.update_xaxes(range=[0, max(counts, default=1) * 1.22])
    return Chart(style(fig), groups)


def timeline(series, unit="1d", measure=None, op="count", chart="timeline"):
    if is_year(series):
        unit = "1y"
        series = pl.select(pl.date(series.cast(pl.Int32), 1, 1)).to_series()
    if measure is None and op != "count":
        raise ValueError("합계와 평균은 측정 열을 지정하세요.")
    groups = period(series, unit).cast(pl.String)
    if measure is not None:
        groups = groups.set(measure.is_null(), None)
    if unit != "hour":
        groups = groups.str.slice(0, 10)
    frame = pl.DataFrame({"x": groups, "y": measure if measure is not None else series}).drop_nulls()
    agg = {"sum": pl.col("y").sum(), "mean": pl.col("y").mean(), "count": pl.len()}[op]
    grouped = frame.group_by("x").agg(agg.alias("v")).sort("x")
    if unit == "hour":
        grouped = grouped.sort(pl.col("x").cast(pl.Int64))
    keys = grouped["x"].to_list()
    y = grouped["v"].to_list()
    fig = go.Figure()
    note = ""
    if chart == "calendar":
        from datetime import date

        cells = [date.fromisoformat(v) for v in keys]
        fig.add_heatmap(
            x=[d.strftime("%G-W%V") for d in cells],
            y=["월화수목금토일"[d.weekday()] for d in cells],
            z=y,
            customdata=[[s] for s in keys],
            colorscale=["#DBF3ED", TEAL],
        )
        fig.update_yaxes(categoryorder="array", categoryarray=list("일토금목수화월"))
    elif unit == "hour":
        fig.add_bar(x=keys, y=y, customdata=[[s] for s in keys])
    else:
        gaps = has_gaps(grouped["x"], unit)
        if gaps:
            note = "관측값이 없는 기간이 있어 점만 표시합니다. 빈 기간을 0으로 채우지 않습니다."
        fig.add_scatter(
            x=keys,
            y=y,
            mode="markers" if gaps else "lines+markers",
            line=dict(color=TEAL, width=2.4),
            marker_size=5,
            customdata=[[s] for s in keys],
            hovertemplate="%{x}<br>%{y:,.2f}<extra></extra>",
        )
        fig.update_xaxes(type="date", tickformat={"1mo": "%Y-%m", "1y": "%Y"}.get(unit, "%Y-%m-%d"))
        fig.update_yaxes(rangemode="tozero")
    return Chart(style(fig), groups, note)


def histogram(series):
    values = series.cast(pl.Float64).to_numpy()
    valid = np.isfinite(values)
    source = values[valid]
    scaled = bool(
        len(source) >= 40 and source.min() >= 0 and source.max() > max(1, np.quantile(source, 0.90)) * 20
    )
    axis = np.log10(1 + values) if scaled else values
    counts, edges = np.histogram(axis[valid], bins=min(40, max(1, round(valid.sum() ** 0.5))))
    ids = np.digitize(axis, edges[1:-1])
    centers = (edges[1:] + edges[:-1]) / 2
    if scaled:
        edges = np.power(10, edges) - 1
    labels = [f"{a:,.5g} – {b:,.5g}" for a, b in zip(edges, edges[1:])]
    fig = go.Figure(
        go.Bar(
            x=centers,
            y=counts,
            text=labels,
            textposition="none",
            customdata=[[i] for i in range(len(counts))],
            hovertemplate="%{text}<br>%{y:,}건<extra></extra>",
        )
    )
    note = (
        "분포가 한쪽으로 치우쳐 가로축만 log₁₀(1+값)으로 변환했습니다. 구간은 원 단위입니다."
        if scaled
        else ""
    )
    if scaled:
        fig.update_xaxes(title="log₁₀(1 + 값)")
    return Chart(style(fig).update_layout(bargap=0.035), pl.Series(np.where(valid, ids, -1)), note)


def build(series, chart, config):
    if chart in {"bar", "pareto", "tree", "stack"}:
        return bars(series, config, chart)
    if chart == "duplicates":
        return bars(
            pl.when(series.is_null())
            .then(pl.lit("결측"))
            .when(series.is_duplicated())
            .then(pl.lit("중복 그룹"))
            .otherwise(pl.lit("유일"))
            .alias("g")
            .pipe(lambda e: pl.select(e).to_series()),
            config,
        )
    if chart in {"timeline", "hour", "calendar"}:
        unit = "hour" if chart == "hour" else "1d"
        if chart == "timeline" and is_year(series):
            unit = "1y"
        elif chart == "timeline" and (series.max() - series.min()).days > 366:
            unit = "1mo"
        return timeline(series, unit, chart=chart)
    if chart == "length":
        return histogram(series.str.len_chars())
    if chart == "histogram":
        return histogram(series)
    vals = series.cast(pl.Float64).to_numpy()
    ids = np.flatnonzero(np.isfinite(vals))
    fig = go.Figure()
    if chart == "box":
        m = describe(series)
        lo, hi = m["lower"], m["upper"]
        out = (vals[ids] < lo) | (vals[ids] > hi)
        valid = vals[ids[~out]]
        if len(valid):
            fig.add_box(
                q1=[m["q1"]],
                median=[m["median"]],
                q3=[m["q3"]],
                lowerfence=[float(valid.min())],
                upperfence=[float(valid.max())],
                x=[0],
                name=series.name,
                boxpoints=False,
            )
        marked = ids[out][: config.max_points]
        fig.add_scatter(
            x=[0] * len(marked),
            y=vals[marked],
            mode="markers",
            marker_color=ACCENT,
            customdata=[[int(i)] for i in marked],
            hovertemplate="%{y:,}<extra>이상치 후보</extra>",
        )
        fig.update_xaxes(visible=False)
        return Chart(
            style(fig), note=f"IQR 1.5배 밖 {out.sum():,}개 · 점은 최대 {config.max_points:,}개"
        )
    order = ids[vals[ids].argsort()]
    ranks = np.linspace(0, len(ids) - 1, num=min(config.max_points, len(ids)), dtype=int)
    points = order[ranks]
    data = vals[points]
    keys = [[int(i)] for i in points]
    if chart == "ecdf":
        fig.add_scatter(
            x=data,
            y=(ranks + 1) / len(ids),
            mode="lines+markers",
            line_shape="hv",
            marker_size=4,
            customdata=keys,
        )
        fig.update_yaxes(tickformat=".0%")
    elif chart == "qq":
        from scipy.special import ndtri

        fig.add_scatter(x=ndtri((ranks + 0.5) / len(ids)), y=data, mode="markers", customdata=keys)
        fig.update_xaxes(title="표준정규 이론 분위수")
    elif chart == "violin":
        fig.add_violin(y=data, points="all", marker_size=3, customdata=keys, name=series.name)
    else:
        from scipy.stats import gaussian_kde

        x = np.linspace(data.min(), data.max(), 128)
        fig.add_scatter(x=x, y=gaussian_kde(data)(x), mode="lines", fill="tozeroy")
        return Chart(style(fig), note=f"표본 {len(data):,}개로 추정한 밀도 · 입력 행은 아래에서 확인")
    return Chart(
        style(fig),
        note=f"유효 {len(ids):,}개 중 순위 간격으로 {len(data):,}개 표시"
        if len(points) < len(ids)
        else "",
    )
