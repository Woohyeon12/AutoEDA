"""Relationship, hypothesis and anomaly views."""

from typing import Any

import numpy as np
import plotly.graph_objects as go
import polars as pl
import streamlit as st

from autoeda.domain import CATEGORIES as CATEGORY
from autoeda.domain import NUMERIC
from autoeda.statistics import describe, multivariate_mask, outlier_mask
from autoeda.statistics import hypothesis as h
from autoeda.statistics.relationship import (
    KINDS,
    TEMPORAL,
    pair_types,
    prepare,
    recommend,
    route,
    selected_rows,
)
from autoeda.temporal import has_gaps, is_calendar, precision

GREEN = "#116B5A"
ORANGE = "#E48152"
METHODS = {
    "iqr": "IQR · 1.5배",
    "extreme": "극단 후보 · IQR 3배",
    "zscore": "Z-Score · ±3",
    "modified_zscore": "Modified Z-Score · ±3.5",
    "rolling": "이동 통계 · 직전 구간 평균 ±3σ",
    "domain": "업무 규칙 · 허용 범위",
    "isolation": "Isolation Forest",
    "lof": "Local Outlier Factor",
    "dbscan": "DBSCAN",
}
OUTLIER_GUIDE = {
    "iqr": "값을 순서대로 놓았을 때 가운데 절반의 폭을 IQR이라고 합니다. 이 구간 양쪽에서 IQR의 1.5배보다 더 멀리 떨어진 값을 찾습니다.",
    "extreme": "가운데 절반이 차지하는 구간의 폭(IQR)을 기준으로 양쪽 끝에서 그 폭의 3배보다 더 멀리 떨어진 값을 찾습니다.",
    "zscore": "평균에서 표준편차의 3배보다 더 멀리 떨어진 값을 찾습니다. 표준편차는 값이 평균 주변에 얼마나 퍼져 있는지 나타냅니다.",
    "modified_zscore": "가운데 값(중앙값)과 각 값 사이의 거리로 평소의 퍼짐을 구합니다. 극단적으로 크거나 작은 값의 영향을 덜 받습니다.",
    "rolling": "바로 앞 구간의 평균에서 그 구간의 표준편차(퍼진 정도)의 3배보다 더 멀리 떨어진 값을 찾습니다.",
    "domain": "직접 정한 최솟값보다 작거나 최댓값보다 큰 값을 찾습니다. 양쪽 경계값은 허용합니다.",
    "isolation": "여러 열을 무작위 기준으로 나눌 때 다른 행에서 쉽게 분리되는 행을 찾습니다.",
    "lof": "비슷한 행이 주변에 얼마나 모여 있는지 비교해 이웃보다 유독 동떨어진 행을 찾습니다.",
    "dbscan": "지정한 거리(이웃 반경) 안에 충분한 수의 행이 모여 형성된 무리에 속하지 않는 행을 찾습니다.",
}


def _rows(raw: pl.DataFrame, ids: pl.Series) -> None:
    ids = ids.filter(ids.is_between(1, raw.height)).unique().sort()
    if ids.is_empty():
        return
    st.caption(f"원본 {len(ids):,}행 · 머리글 다음 행이 1번입니다. 최대 1,000행을 표시합니다.")
    ids = ids.head(1000)
    name = "원본 행"
    while name in raw.columns:
        name += "#"
    st.dataframe(pl.DataFrame({name: ids}).hstack(raw[ids - 1]), hide_index=True)


def _plot(fig: go.Figure, key: str) -> list[dict[str, Any]]:
    fig.update_layout(
        height=400,
        margin=dict(t=16, b=20, r=16, l=16),
        colorway=[GREEN, ORANGE, "#5387B9", "#8A73AD", "#CEAC4E", "#54A799"],
        legend=dict(orientation="h"),
        clickmode="event+select",
    )
    event: Any = st.plotly_chart(fig, key="stat_chart_" + key, on_select="rerun", theme=None)
    return event["selection"]["points"]


def _outliers(raw: pl.DataFrame, data: pl.DataFrame, numeric: list[str]) -> None:
    if not numeric:
        st.info("이상치 분석에는 수치 열이 필요합니다.")
        return
    method = st.selectbox(
        "탐지 방식", list(METHODS), format_func=METHODS.__getitem__, key="stat_out_method"
    )
    st.caption(OUTLIER_GUIDE[method])
    multi = method in {"isolation", "lof", "dbscan"}
    params: dict[str, Any] = {}
    warnings: list[str] = []
    if multi:
        measures = [c for c in numeric if not is_calendar(data[c]) and data[c].min() != data[c].max()]
        names = st.multiselect("수치 열", numeric, default=measures[:3], key="stat_dims")
        if len(names) < 2:
            st.info("수치 열을 2개 이상 선택하세요.")
            return
        st.caption(
            "선택한 열에 빠진 값이 있는 행은 제외합니다. 측정 단위가 큰 열이 판정을 좌우하지 않도록 각 열의 크기 기준을 맞춥니다. 그림에는 첫 두 열만 표시합니다."
        )
        if method == "dbscan":
            a, b = st.columns(2)
            params["eps"] = a.number_input("이웃 반경", min_value=0.01, value=0.5, key="stat_eps")
            params["min_samples"] = b.number_input("최소 표본 수", min_value=2, value=5, key="stat_min")
        mask = multivariate_mask(data.select(names), method, **params)
    else:
        names = [st.selectbox("수치 열", numeric, key="stat_measure")]
        s = data[names[0]]
        summary = describe(s)
        if not summary["count"]:
            st.info("유효한 수치가 없습니다.")
            return
        if method == "domain":
            a, b = st.columns(2)
            params["lower"] = a.number_input("최솟값", value=summary["min"], key="stat_low_" + s.name)
            params["upper"] = b.number_input("최댓값", value=summary["max"], key="stat_high_" + s.name)
        if method == "rolling":
            if len(s) < 3:
                st.info("이동 통계에는 3행 이상이 필요합니다.")
                return
            params["window"] = st.number_input(
                "직전 연속 행 수",
                min_value=2,
                max_value=len(s) - 1,
                value=min(20, len(s) - 1),
                key="stat_window",
            )
            st.caption(
                "현재 행 순서를 사용합니다. 시간순 정렬 여부를 확인하세요. 구간 내 결측이 있으면 판정을 건너뜁니다."
            )
        mask = outlier_mask(s, method, **params)
        if method in {"iqr", "extreme"} and summary["iqr"] == 0:
            warnings.append(
                f"IQR이 0입니다. 1.5배와 3배 기준 모두 {summary['q1']:,.5g} 이외의 값을 전부 후보로 표시합니다. "
                "큰 편차만 구별하려면 업무 규칙에서 허용 범위를 지정하세요."
            )
        elif method == "iqr" and summary["lower"] is not None and summary["upper"] is not None:
            st.caption(
                f"판정 범위 {summary['lower']:,.5g} ~ {summary['upper']:,.5g} · 3 IQR을 넘는 극단 후보 {summary['extreme_outliers']:,}행"
            )
    if any(is_calendar(data[c]) for c in names):
        warnings.append(
            "연도 등 달력값이 포함되어 있습니다. 기간별 관측 빈도 차이가 후보 판정에 영향을 줄 수 있습니다."
        )
    for warning in warnings:
        st.warning(warning)
    valid = data.select(pl.all_horizontal(pl.col(names).is_finite())).to_series().fill_null(False)
    if method == "rolling":
        window = params["window"]
        valid &= valid.cast(pl.Int64).shift(1).rolling_sum(window).eq(window).fill_null(False)
        if not valid.any():
            st.info("결측값 없이 연속된 관측값이 부족합니다. 이동 구간을 줄여 보세요.")
            return
    st.session_state["stat_result"] = {
        "method": METHODS[method],
        "columns": names,
        "count": int(mask.sum()),
        "valid": int(valid.sum()),
        "parameters": params,
        "warnings": warnings,
    }
    st.subheader(f"이상치 후보 {mask.sum():,}행")
    st.caption(
        f"판정한 행 {int(valid.sum()):,}개 · 유효값 또는 구간 부족으로 제외한 행 {len(valid) - int(valid.sum()):,}개"
    )
    st.caption(
        "후보에는 실제로 드문 정상 기록도 포함될 수 있습니다. 점을 선택해 원본을 확인하세요. 자동 삭제되는 행은 없습니다."
    )
    plot = pl.DataFrame(
        {
            "row": pl.int_range(1, len(mask) + 1, eager=True),
            "flag": mask,
            "y": data[names[1 if multi else 0]],
        }
    )
    if multi:
        plot = plot.with_columns(data[names[0]].alias("x"))
    plot = plot.filter(valid)
    fig = go.Figure()
    for flag, title, color in [(False, "일반", GREEN), (True, "후보", ORANGE)]:
        part = plot.filter(pl.col("flag") == flag).drop_nulls()
        if len(part) > 4000:
            st.caption(f"{title} 점은 4,000개를 무작위로 표시합니다.")
            part = part.sample(n=4000, seed=42)
        fig.add_scattergl(
            x=part["x" if multi else "row"],
            y=part["y"],
            mode="markers",
            name=title,
            marker=dict(color=color, size=9 if flag else 6, opacity=0.9 if flag else 0.55),
            customdata=part.select("row").to_numpy().tolist(),
            hovertemplate="원본 %{customdata[0]}행 · %{y}",
        )
    fig.update_layout(
        xaxis_title=names[0] if multi else "원본 행", yaxis_title=names[1] if multi else names[0]
    )
    points = _plot(fig, "out" + repr((method, names, params)))
    ids = [p["customdata"][0] for p in points if p.get("customdata")]
    _rows(raw, pl.Series(ids) if ids else mask.arg_true() + 1)


def _reading(family: tuple[str, ...], method: str) -> str:
    if family == h.NORMALITY:
        return "값의 분포가 평균을 중심으로 좌우가 대칭인 종 모양(정규분포)과 다르다"
    if family == h.STATIONARITY:
        if method == "ADF":
            return "한 번의 충격이 사라지지 않고 계속 남는 형태(단위근)와 다르다"
        return "시간이 지나도 일정한 수준 주변에서 움직인다는 가정이 맞지 않는다"
    if family == h.CORRELATIONS:
        return (
            "두 열 사이에 직선 관계가 있다"
            if method == "Pearson"
            else "두 열의 값 순위 사이에 관련이 있다"
        )
    if family == h.PAIRED:
        return (
            "같은 행에서 짝을 이룬 두 값의 평균 차이가 0과 다르다"
            if method == "Paired t-test"
            else "행별 차이의 분포가 0을 중심으로 대칭을 이루지 않는다"
        )
    if family == h.INDEPENDENCE:
        return "두 열의 범주가 서로 관련이 있다"
    if method == "Levene":
        return "집단별로 값이 퍼진 정도가 다르다"
    if method in {"Mann-Whitney U", "Kruskal-Wallis"}:
        return "집단에 따라 값의 분포에 차이가 있다"
    return "집단에 따라 평균에 차이가 있다"


def _stats(data: pl.DataFrame, numeric: list[str], categories: list[str]) -> None:
    options: dict[str, tuple[str, ...]] = {}
    if numeric:
        options.update({"정규성": h.NORMALITY, "시계열 정상성": h.STATIONARITY})
    if numeric and categories:
        options["독립 집단 비교·등분산"] = h.GROUPS
    if len(numeric) > 1:
        options.update({"상관관계": h.CORRELATIONS, "대응 표본 비교": h.PAIRED})
    if len(categories) > 1:
        options["범주형 독립성"] = h.INDEPENDENCE
    if not options:
        st.info("수치 열 1개 이상 또는 범주 열 2개 이상이 필요합니다.")
        return
    a, b = st.columns(2)
    questions = {
        "정규성": "값이 종 모양으로 분포하나요?",
        "시계열 정상성": "시간이 지나도 일정한 수준을 유지하나요?",
        "독립 집단 비교·등분산": "집단별로 값이나 퍼진 정도가 다른가요?",
        "상관관계": "두 수치가 함께 변하나요?",
        "대응 표본 비교": "같은 대상의 두 측정값이 다른가요?",
        "범주형 독립성": "두 분류 항목이 서로 관련 있나요?",
    }
    label = a.selectbox(
        "분석 목적", list(options), format_func=lambda k: f"{questions[k]} · {k}", key="stat_family"
    )
    family = options[label]
    method = b.selectbox("검정 방법", ["자동", *family], key="stat_method_" + label)
    a, b = st.columns(2)
    x = a.selectbox(
        "집단 열" if family == h.GROUPS else "변수 X",
        categories if family in (h.GROUPS, h.INDEPENDENCE) else numeric,
        key="stat_x_" + label,
    )
    y = None
    if family not in (h.NORMALITY, h.STATIONARITY):
        choices = categories if family == h.INDEPENDENCE else numeric
        y = b.selectbox("변수 Y", [c for c in choices if c != x], key="stat_y_" + label)
    alpha = st.select_slider(
        "유의수준",
        options=[0.01, 0.05, 0.10],
        value=0.05,
        key="stat_alpha",
        help="p값과 비교할 기준입니다. 작게 정할수록 차이나 관련이 있다고 판단하려면 더 뚜렷한 근거가 필요합니다.",
    )
    condition = (
        "행별 대응과 쌍 간 독립성"
        if family == h.PAIRED
        else "현재 행이 등간격 시간순인지"
        if family == h.STATIONARITY
        else "관측치의 독립성"
    )
    confirmed = st.checkbox(
        condition + " 확인",
        key="stat_confirm_" + repr((label, x, y)),
        help=(
            "같은 행에 한 대상의 두 측정값이 있고 서로 다른 행의 측정은 독립적이어야 합니다."
            if family == h.PAIRED
            else "오래된 순서부터 같은 시간 간격으로 기록됐는지 확인하세요."
            if family == h.STATIONARITY
            else "한 대상에서 여러 번 측정한 값을 각각 다른 대상처럼 세고 있지 않은지 확인하세요."
        ),
    )
    if data.height > 50000 and not st.button("전체 유효 행으로 검정", key="stat_run"):
        return
    r = h.test_result(
        family, data[x], data[y] if y else None, method=method, alpha=alpha, confirmed=confirmed
    )
    if any(c in numeric and is_calendar(data[c]) for c in r["columns"]):
        r["warnings"].append(
            "연도 등 달력값이 포함되어 있습니다. 기간별 변화는 관계 분석의 시계열 집계로 확인하세요."
        )
    st.session_state["stat_result"] = r
    st.subheader(r["method"])
    claim = _reading(family, r["method"])
    evidence = "있습니다." if r["reject"] else "부족합니다."
    st.write(f"선택한 판단 기준({alpha:.0%})에서 ‘{claim}’라는 해석을 뒷받침할 근거가 {evidence}")
    if family == h.CORRELATIONS:
        st.caption(
            "상관계수는 +1에 가까울수록 같은 방향, −1에 가까울수록 반대 방향으로 움직이는 경향이 큽니다. 상관만으로 원인을 알 수는 없습니다."
        )
    st.caption(
        "p값은 아래의 출발 가정이 맞다고 할 때 지금만큼 또는 더 극단적인 결과가 나올 확률입니다. "
        "p값이 판단 기준(유의수준)보다 작으면 이 가정에 의문을 가질 근거가 있습니다. 실제 차이의 크기는 따로 확인하세요."
    )
    a, b, c = st.columns(3)
    a.metric("검정에 사용한 행 수", f"{r['n']:,}")
    b.metric(
        r.get("statistic_name", "검정통계량"),
        f"{r['statistic']:.5g}",
        help="선택한 방법으로 자료의 특징을 한 숫자로 요약한 값입니다. 그 의미와 척도는 방법마다 다릅니다.",
    )
    c.metric("p값", f"{r.get('p_bound', '')}{r['p_value']:.5g}")
    st.caption("출발 가정(귀무가설) · " + r["null"])
    if not r["reject"]:
        st.caption("근거가 부족하더라도 출발 가정이 맞다고 확정할 수는 없습니다.")
    if not confirmed:
        st.warning(condition + " 미확정 · 검정 결과를 잠정적으로 해석하세요.")
    for warning in r["warnings"]:
        st.warning(warning)
    st.caption(r["reason"])
    st.caption(
        "효과크기는 차이나 관련이 얼마나 큰지 나타냅니다. 신뢰구간은 표본으로 추정한 값에 얼마나 불확실성이 있는지 보여 줍니다."
    )
    interval = (
        " · ".join(f"{v:.5g}" if v is not None else "무한 경계" for v in r["ci"]) if r["ci"] else ""
    )
    effect = f"{r['effect_name']} {r['effect']:.5g}" if r["effect"] is not None else "별도 산출하지 않음"
    st.table(
        {
            "항목": [
                "전제조건",
                "효과크기",
                f"{1 - alpha:.0%} 신뢰구간",
                "빈 값·무한대 등으로 제외한 행 수",
                "여러 번 검정할 때의 오판 위험 보정",
            ],
            "내용": [
                r["assumptions"],
                effect,
                r["ci_target"] + " " + interval,
                str(r["excluded"]),
                r["correction"],
            ],
        }
    )
    if "groups" in r:
        st.write("집단별 표본 수", r["groups"])
    if "columns_order" in r:
        st.write("오즈비 계산 순서", {"행": r["rows"], "열": r["columns_order"]})
    if "lag" in r:
        st.caption(f"적용 시차 {r['lag']}")
    if method == "자동" and family in (h.PAIRED, h.GROUPS, h.CORRELATIONS):
        st.caption(
            "자동 선택은 탐색용입니다. 정규성 검토에는 집단별 최대 5,000건을 고정 난수로 추출합니다. 사전 검정에 따른 선택 효과는 보정하지 않습니다."
        )


def _relationships(raw: pl.DataFrame, data: pl.DataFrame, types: dict[str, str]) -> None:
    types = pair_types(data, types)
    cols = [c for c, t in types.items() if t in CATEGORY | NUMERIC | TEMPORAL | {"text"}]
    choices = [x for x in cols if any(x != y and route(types[x], types[y]) for y in cols)]
    if not choices:
        st.info(
            "호환되는 두 열이 필요합니다. 이미지 특성·객체를 비교하려면 분석 결과 테이블을 선택하세요."
        )
        return
    ranked = recommend(data, types)
    if ranked:
        with st.expander("추천 조합과 선정 기준"):
            st.caption(
                "결측이 적은 최대 24열과 2,000행 표본에서 유효 쌍 수, 범주 수, 분석 비용 및 수치 상관 강도를 고려합니다. 식별자는 제외합니다."
            )
            st.dataframe(
                [{"X": u, "Y": v, "분석": k, "추천 점수": round(s * 100, 1)} for u, v, k, s in ranked],
                hide_index=True,
            )
    a, b = st.columns(2)
    first = ranked[0][0] if ranked else choices[0]
    x = a.selectbox("첫 번째 열", choices, index=choices.index(first), key="stat_rel_x")
    ys = [c for c in cols if x != c and route(types[x], types[c])]
    index = ys.index(ranked[0][1]) if ranked and x == first else 0
    y = b.selectbox("두 번째 열", ys, index=index, key="stat_rel_y_" + x)
    match = route(types[x], types[y])
    assert match
    label, swap = match
    if swap:
        x, y = y, x
    warnings: list[str] = []
    pair = prepare(data, x, y, label, warnings=warnings)
    if pair.is_empty():
        st.info("두 열에 함께 유효한 값이 없습니다.")
        return
    xs, ys_kind = KINDS[label]
    st.subheader(label)
    period = ""
    if xs == "text":
        st.caption("한글·영문·숫자 단위로 나눈 뒤 행마다 한 번씩 세어 상위 20개 단어를 사용합니다.")
    if xs == "date":
        if types[x] == "year":
            period = "연도"
            bucket = pl.col("x").cast(pl.Int64).cast(pl.String)
        elif types[x] == "time":
            period = "시간"
            bucket = pl.col("x").dt.strftime("%H시")
        else:
            periods = ["월", "연도"] if precision(raw[x], data[x]) == "month" else ["일", "월", "연도"]
            period = st.radio("기간", periods, horizontal=True, key="stat_period_" + x)
            bucket = pl.col("x").dt.strftime({"일": "%Y-%m-%d", "월": "%Y-%m", "연도": "%Y"}[period])
        pair = pair.with_columns(bucket)
    n = pair["row"].n_unique()
    result: dict[str, Any] = {
        "columns": [x, y],
        "method": label,
        "n": n,
        "excluded": len(raw) - n,
        "warnings": warnings,
    }
    st.caption(
        f"원본 {len(raw):,}행 중 {n:,}행 사용 · 그래프에서 점이나 막대를 선택해 원본을 확인하세요."
    )
    fig = go.Figure()
    direct = xs in ("number", "latitude", "category") and ys_kind != "category"
    ytitle = y
    if direct:
        sample = pair if len(pair) <= 5000 else pair.sample(n=5000, seed=42)
        if len(sample) < len(pair):
            st.caption("그림은 5,000행 표본입니다. 요약값은 전체 유효 행 기준입니다.")
        custom = sample.select("row").to_numpy().tolist()
        if xs == "category":
            st.caption(
                "상자 안의 선은 값을 순서대로 놓았을 때의 가운데 값(중앙값)입니다. 상자는 가운데 절반의 범위입니다. 표준편차가 클수록 값이 평균 주변에 넓게 퍼져 있습니다."
            )
            fig.add_box(x=sample["x"], y=sample["y"], boxpoints="all", jitter=0.35, customdata=custom)
            summary = (
                pair.group_by("x")
                .agg(
                    pl.len().alias("표본"),
                    pl.col("y").mean().alias("평균"),
                    pl.col("y").median().alias("중앙값"),
                    pl.col("y").std().alias("표준편차"),
                )
                .sort(["표본", "x"], descending=[True, False])
            )
            result["groups"] = summary.to_dicts()
            if summary["표본"].min() == 1:
                warnings.append("관측값이 하나인 집단은 표준편차를 계산할 수 없습니다.")
        elif xs == "latitude":
            fig.add_histogram2d(
                x=pair["y"],
                y=pair["x"],
                nbinsx=48,
                nbinsy=36,
                colorscale=["#ffffff", "#6DAF9C"],
                showscale=False,
                hoverinfo="skip",
            )
            fig.add_scattergl(x=sample["y"], y=sample["x"], mode="markers", customdata=custom)
            fig.update_yaxes(scaleanchor="x")
            st.caption(
                "오프라인 좌표 지도 · 배경은 전체 밀도, 점은 선택 가능한 표본입니다. 가로축은 경도, 세로축은 위도입니다."
            )
        else:
            fig.add_scattergl(
                x=sample["x"],
                y=sample["y"],
                mode="markers",
                marker=dict(opacity=0.6),
                customdata=custom,
                name="관측값",
            )
            if pair["x"].n_unique() > 1 and pair["y"].n_unique() > 1:
                from scipy.stats import linregress

                fit = linregress(pair["x"].to_numpy(), pair["y"].to_numpy())
                limits = np.array([pair["x"].min(), pair["x"].max()])
                fig.add_scatter(
                    x=limits, y=limits * fit.slope + fit.intercept, mode="lines", name="최소제곱 회귀"
                )
                result.update(
                    pearson=float(fit.rvalue), slope=float(fit.slope), intercept=float(fit.intercept)
                )
                st.write(
                    f"Pearson r = {fit.rvalue:.4f}　·　R² = {fit.rvalue**2:.4f}　·　Y = {fit.slope:.4g} X {fit.intercept:+.4g}"
                )
                st.caption(
                    "직선은 두 값이 함께 변하는 경향을 보여 줍니다. 상관계수 r은 +1에 가까우면 같은 방향, −1에 가까우면 반대 방향입니다. "
                    f"이 직선으로 설명되는 Y의 변동 비율(R²)은 {fit.rvalue**2:.1%}입니다. 원인과 결과를 뜻하지 않습니다."
                )
    elif ys_kind == "category":
        if xs == "date":
            counts_by_date = pair.group_by("x", "y").len().sort(["x", "y"])
            result.update(
                period=period,
                groups=counts_by_date.head(200).to_dicts(),
                group_count=len(counts_by_date),
            )
            for part in counts_by_date.partition_by("y", maintain_order=True):
                fig.add_bar(
                    x=part["x"],
                    y=part["len"],
                    name=part["y"][0],
                    customdata=part.select("x", "y").to_numpy().tolist(),
                )
            fig.update_layout(barmode="stack")
        else:
            rows, columns, counts = h.contingency(pair["x"], pair["y"])
            st.caption("두 분류가 함께 나타난 행 수입니다. 색이 진할수록 해당 조합이 자주 나타났습니다.")
            fig.add_heatmap(x=rows, y=columns, z=counts.T, colorscale=["#F0F6F3", GREEN])
            # Heatmap cells alone do not emit Plotly selection events.
            cells = pair.group_by("x", "y").len()
            fig.add_scatter(
                x=cells["x"],
                y=cells["y"],
                mode="markers",
                showlegend=False,
                customdata=cells.select("x", "y").to_numpy().tolist(),
                marker=dict(size=14, opacity=0.03),
                hoverinfo="skip",
            )
            result.update(rows=rows, categories=columns, counts=counts.tolist())
        ytitle = "빈도" if xs == "date" else y
    else:
        value = pl.col("y")
        measures = {
            "평균": value.mean(),
            "중앙값": value.median(),
            "합계": value.sum(),
            "유효 행 수": value.count(),
        }
        measure = "평균"
        if xs == "date":
            measure = st.radio(
                "집계 방식", list(measures), horizontal=True, key="stat_agg_" + repr((x, y))
            )
            result.update(period=period, aggregation=measure)
        grouped = pair.group_by("x").agg(measures[measure], pl.len().alias("n"))
        grouped = (
            grouped.sort("x") if xs == "date" else grouped.sort(["y", "x"], descending=[True, False])
        )
        ytitle = y + " " + measure
        result.update(groups=grouped.head(200).to_dicts(), group_count=len(grouped))
        if xs == "date":
            unit = {"일": "1d", "월": "1mo", "연도": "1y"}.get(period)
            gaps = has_gaps(grouped["x"], unit) if unit else False
            if gaps:
                warnings.append(
                    "유효한 관측값이 없는 기간이 있어 점만 표시합니다. 빈 기간을 0으로 채우지 않습니다."
                )
            fig.add_scatter(
                x=grouped["x"],
                y=grouped["y"],
                mode="markers" if gaps else "lines+markers",
                customdata=grouped.select("x").to_numpy().tolist(),
            )
        else:
            fig.add_bar(
                x=grouped["x"], y=grouped["y"], customdata=grouped.select("x").to_numpy().tolist()
            )
    fig.update_layout(
        xaxis_title=y if xs == "latitude" else x, yaxis_title=x if xs == "latitude" else ytitle
    )
    if result.get("group_count", 0) > 200:
        warnings.append("그래프에는 전체 집단을 표시하고 JSON 요약에는 처음 200개 집단만 저장합니다.")
    for warning in warnings:
        st.warning(warning)
    st.session_state["stat_result"] = result
    points = _plot(fig, "rel" + repr((x, y, label, period, result.get("aggregation"))))
    if direct:
        ids = [p["customdata"][0] for p in points if p.get("customdata")]
        if ids:
            _rows(raw, pl.Series(ids))
        if xs == "category":
            st.dataframe(result["groups"], hide_index=True)
    else:
        selected = [p["customdata"] for p in points if p.get("customdata")]
        if not selected and ys_kind == "category" and xs != "date":
            a, b = st.columns(2)
            u = a.selectbox("교차표의 가로 항목", rows, index=None, key="stat_cell_x")
            v = b.selectbox("교차표의 세로 항목", columns, index=None, key="stat_cell_y")
            if u is None or v is None:
                return
            selected = [[u, v]]
        if selected:
            _rows(raw, selected_rows(pair, selected, ys_kind == "category"))


def render(page: str, raw: pl.DataFrame, clean: pl.DataFrame, types: dict[str, str]) -> None:
    st.session_state.pop("stat_result", None)
    try:
        if page == "relationships":
            _relationships(raw, clean, types)
            return
        numeric = [c for c, t in types.items() if t in NUMERIC]
        numeric.sort(
            key=lambda c: (
                clean[c].count() < 3 or clean[c].min() == clean[c].max(),
                is_calendar(clean[c]),
            )
        )
        if page == "statistics":
            categories = [c for c, t in types.items() if t in CATEGORY]
            categories.sort(key=lambda c: not 2 <= clean[c].drop_nulls().n_unique() <= 100)
            _stats(clean, numeric, categories)
        elif page == "outliers":
            _outliers(raw, clean, numeric)
    except (ValueError, ArithmeticError, np.linalg.LinAlgError, pl.exceptions.PolarsError) as exc:
        st.warning(f"분석 조건을 확인하세요. {exc}")
