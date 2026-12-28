import re

import plotly.graph_objects as go
import polars as pl
import streamlit as st

from autoeda.domain import CATEGORIES, NUMERIC
from autoeda.loaders import fresh
from autoeda.reporting import LABELS, quality_rows, summary
from autoeda.temporal import has_gaps
from autoeda.visualization.charts import ACCENT, TEAL, Chart, bars, build, style, timeline


def rows(raw, ids):
    if not len(ids):
        return
    st.caption(f"선택한 원본 {len(ids):,}행 · 최대 1,000행 표시 · 첫 데이터가 1번")
    st.dataframe(
        raw.with_row_index(fresh("원본 행", raw.columns), offset=1)[ids[:1000]], hide_index=True
    )


def show(plot: Chart, raw, key):
    event = st.plotly_chart(
        plot.fig, theme=None, on_select="rerun", key=key, config={"displaylogo": False}
    )
    if plot.note:
        st.caption(plot.note)
    ids = plot.selected(event.selection.points, len(raw))
    rows(raw, ids)
    return ids


def metrics(table):
    q = table.quality
    values = [
        ("전체 행", f"{table.raw.height:,}"),
        ("전체 열", f"{table.raw.width:,}"),
        ("빈칸 비율", f"{table.missing_rate:.2%}"),
        ("이상치 후보 · 셀", f"{table.outliers:,}"),
        ("중복 행", f"{q['duplicates']:,}"),
        ("품질 점수", f"{q['score']:.1f}" if q["score"] is not None else "—"),
    ]
    hints = (
        "머리글을 뺀 기록 수입니다. 같은 대상이 여러 행에 있을 수 있습니다.",
        "기록마다 수집하는 항목 수입니다.",
        "모든 칸 중 값이 없다고 판정한 칸의 비율입니다. 결측률이라고도 합니다.",
        "값을 순서대로 놓고 가운데 절반의 폭(IQR)을 구합니다. 양 끝에서 이 폭의 1.5배보다 더 떨어진 칸을 셉니다.",
        "모든 열이 같은 행은 처음 한 번을 빼고 셉니다. 집계에는 중복 행도 포함합니다.",
        "적용 가능한 검사에 중요도를 반영한 100점 만점의 참고 점수입니다. 실제 값이 맞을 확률을 뜻하지 않습니다.",
    )
    for col, (label, value), hint in zip(st.columns(6), values, hints):
        col.metric(label, value, help=hint)

    if table.outliers:
        st.caption(
            f"평소 범위에서 크게 벗어난 값이 {table.outlier_rows:,}개 행에 있습니다. "
            "한 행에 여러 칸이 해당할 수 있습니다. 연도는 제외하며 후보도 집계에 포함합니다."
        )


def header(title, description):
    st.subheader(title)
    st.caption(description)


def corpus(tables, meta):
    counts = meta["counts"]
    money = meta["finance"]
    with st.container(horizontal=True, vertical_alignment="center"):
        st.title("MCP 데이터 현황")
        st.badge("로컬 사본 · 읽기 전용", icon=":material/lock:", color="green", width="content")
    st.caption("전체 수록 자료  /  문서 기준 집계와 기업별 연결 기록을 구분합니다.")
    with st.container(border=True):
        for col, (k, title) in zip(
            st.columns(6),
            [
                ("news", "뉴스"),
                ("patent", "특허 문서"),
                ("paper", "논문"),
                ("companies", "명부 종목"),
                ("finance", "재무 원본"),
                ("tech", "기술·인력"),
            ],
        ):
            col.metric(title, f"{counts[k]:,}")
    a, b = st.columns([1.6, 1])
    annual = tables["annual"].raw
    monthly = tables["monthly"].raw
    years = annual.with_row_index("idx").filter(pl.all_horizontal(pl.all().is_not_null())).sort("year")
    with a, st.container(border=True):
        header("월별 문서 수", "공통 수록 월 · 점을 눌러 원문 보기")
        data = monthly.with_row_index("idx").drop_nulls().sort("month")
        if len(data):
            st.caption(
                f"{data['month'][0][:7]} ~ {data['month'][-1][:7]} · 공통 {len(data):,}개월 / "
                f"뉴스 {data['news_count'].sum():,}건 · 특허 문서 {data['patent_count'].sum():,}건"
            )
        gaps = has_gaps(data["month"], "1mo")
        if gaps:
            st.caption("공통 수록 월이 연속되지 않아 점만 표시합니다.")
        fig = go.Figure()
        for key, label, color in [("news_count", "뉴스", TEAL), ("patent_count", "특허 문서", ACCENT)]:
            fig.add_scatter(
                x=data["month"].to_list(),
                y=data[key].to_list(),
                customdata=[[i] for i in data["idx"]],
                name=label,
                mode="markers" if gaps else "lines+markers",
                marker_size=4,
                line=dict(width=2.3, color=color),
                hovertemplate="%{x|%Y년 %m월} · %{y:,}건<extra>" + label + "</extra>",
            )
        style(fig, 295).update_layout(showlegend=True, legend=dict(orientation="h", y=1.12, x=0))
        fig.update_yaxes(rangemode="tozero", tickformat=",")
        months = show(Chart(fig), monthly, "corpus_month")
        if months:
            selected = st.selectbox("원문을 볼 시점", [monthly["month"][i][:7] for i in months])
            year, month = map(int, selected.split("-"))
            u, v = st.columns(2)
            if u.button("뉴스 열기"):
                return "news", year, month
            if v.button("특허 열기"):
                return "patents", year, month
    with b, st.container(border=True):
        header("연도별 논문 수", "공통 수록 연도 · 발행 기준")
        if len(years):
            st.caption(
                f"{years['year'][0]} ~ {years['year'][-1]} · 공통 {len(years)}개 연도 / 논문 {years['paper_count'].sum():,}편"
            )
        fig = go.Figure(
            go.Bar(
                y=years["year"].cast(pl.String).to_list(),
                x=years["paper_count"].to_list(),
                orientation="h",
                marker_color="#488B86",
                texttemplate="%{x:,}",
                textposition="outside",
                cliponaxis=False,
                customdata=[[i] for i in years["idx"]],
            )
        )
        style(fig, 295).update_yaxes(type="category", autorange="reversed")
        fig.update_xaxes(range=[0, (years["paper_count"].max() or 1) * 1.55], tickformat="~s")
        papers = show(Chart(fig), annual, "corpus_year")
        if papers:
            paper_year = st.selectbox("논문 발행 연도", [annual["year"][i] for i in papers])
            if st.button("논문 열기"):
                return "papers", paper_year, None
    with st.container(border=True):
        header("기업·재무 연결 점검", "금액은 백만원 기준입니다. 미확인 금액은 공란으로 유지합니다.")
        st.caption(
            "단위 환산은 연도별 표본 대조를 통과한 그룹 기준입니다. 개별 금액은 원본 확인이 필요합니다."
        )
        coverage = money["coverage"]
        for col, (key, label) in zip(
            st.columns(4),
            [
                ("rows", "연도·기업 일치"),
                ("sales_million", "매출 비교 가능"),
                ("rnd_million", "연구개발비 수록"),
                ("missing_unit", "재무 단위 미기재"),
            ],
        ):
            col.metric(label, f"{money.get(key, coverage.get(key)):,}")
        if money["checks_status"] != "loaded" or not money["verified_groups"]:
            st.warning("단위 대조를 통과한 그룹이 없어 손익·재무상태표 환산값을 제외했습니다.")
        st.caption(
            f"재무 원본 중 연도 오류 {money['invalid_year']:,}행, 기업 식별 미충족 {money['unmatched_company']:,}행 제외 · "
            f"대조 불일치 {money['mismatches']}개 값 · 기술인력이 직원 수보다 많은 {meta['tech_inconsistent']}행의 비율 제외"
        )
    st.info(
        "최근 수록량은 수집 시점과 공개 지연의 영향을 받습니다. 표본 건수의 변화만으로 실제 산업 동향이나 연구량을 판단하기 어렵습니다.",
        icon=":material/info:",
    )
    with st.expander("수록 기간과 연결 기준", expanded=False):
        st.dataframe(
            annual.sort("year").rename(
                {
                    "year": "연도",
                    "news_count": "뉴스",
                    "patent_count": "특허 문서",
                    "paper_count": "논문",
                }
            ),
            hide_index=True,
        )
        st.write(
            "뉴스는 게시일, 특허 문서는 문서 일자, 논문은 발행 연도 기준입니다. 미수록 기간은 결측으로 표시합니다."
        )
        st.write(
            f"고유 출원번호 {counts['unique_filings']:,}건 · 공동출원이 포함된 기업별 출원 연결 {counts['filings']:,}건. 특허 문서와 집계 범위가 다릅니다."
        )
        st.write(
            "기업별 뉴스는 제목, 논문은 저자 소속에 연결된 자료입니다. 연결이 없는 기업·연도는 미확인으로 표시합니다."
        )
        st.write(
            "손익 등 금액은 공시 표본과 매출을 대조한 연도·단위 그룹에만 환산을 적용합니다. 같은 그룹의 개별 기업 수치는 별도 검증되지 않았습니다. 연구개발비는 원천 필드에 명시된 단위를 사용합니다."
        )
        st.json(meta, expanded=1)


def measures(table):
    return [
        k
        for k, t in table.types.items()
        if t in NUMERIC
        and table.results[k].metrics["count"]
        and table.results[k].metrics.get("precision") != "year"
    ]


def observation_range(dates: pl.Series, values: pl.Series) -> str:
    observed = dates.filter(values.is_not_null()).drop_nulls()
    if not len(observed):
        return ""
    first, last = observed.min(), observed.max()
    before = (dates < first).sum()
    after = (dates > last).sum()
    within = (dates.is_between(first, last) & values.is_null()).sum()
    if not (before or after or within):
        return ""
    return (
        f"값을 확인한 기간은 {str(first)[:10]}부터 {str(last)[:10]}까지입니다. "
        f"값을 쓸 수 없는 행은 첫 관측 전 {before:,}개, 기간 안 {within:,}개, 마지막 관측 후 {after:,}개입니다. "
        "날짜가 있는 원본 행만 셌습니다."
    )


def period_plot(table, col, key):
    d = table.clean[col]
    grain = table.results[col].metrics["precision"]
    units = {"일": "1d", "월": "1mo", "연": "1y", "시간대": "hour"}
    options = {
        "year": ["연"],
        "month": ["월", "연"],
        "time": ["시간대"],
        "datetime": list(units),
        "date": ["일", "월", "연"],
    }[grain]
    if grain in {"date", "datetime"} and (d.max() - d.min()).days > 366:
        options = ["월", "일", *options[2:]]
    numeric = measures(table)
    counts = [
        k
        for k in numeric
        if re.search(r"(?:^|[_. -])(?:count|cnt|qty)$|건수$|수량$", k, re.I)
        and table.types[k] not in {"percent", "currency"}
    ]
    a, b, c = st.columns(3)
    unit = a.selectbox("기간 단위", options, key=key + "_unit_" + col)
    metric = b.selectbox(
        "측정 열",
        [*counts, None, *(k for k in numeric if k not in counts)],
        format_func=lambda k: k or "행 수",
        key=key + "_measure",
    )
    ops = {"합계": "sum", "평균": "mean", "유효값 수": "count"} if metric else {"관측 행 수": "count"}
    op = c.selectbox(
        "연산",
        list(ops),
        index=int(bool(metric and metric not in counts)),
        key=key + "_op_" + str(metric),
        help="합계는 값을 더하고 평균은 그 합을 값이 있는 행 수로 나눕니다. 유효값 수는 값이 있는 행만, 관측 행 수는 날짜나 시간이 있는 행을 셉니다.",
    )
    plot = timeline(d, units[unit], table.clean[metric] if metric else None, ops[op])
    if not plot.groups.count():
        st.info("기간과 측정값이 함께 유효한 행이 없습니다.")
        return
    label = f"{metric} {op}" if metric else op
    plot.fig.update_yaxes(title_text=label)
    st.caption(
        f"{col} · {unit}별 {label} / 전체 {len(d):,}행 중 {plot.groups.count():,}행 사용 · 중복 포함"
    )
    if metric and grain != "time" and (note := observation_range(d, table.clean[metric])):
        st.caption(note)
    show(plot, table.raw, key)


def overview(table, config):
    metrics(table)
    if not len(table.raw):
        st.info("데이터 행이 없습니다. 열 구조는 유형 검토 메뉴에서 확인하세요.")
        return
    numbers = measures(table)
    categories = [
        k
        for k, t in table.types.items()
        if t in CATEGORIES
        and table.profiles[k].unique
        and table.results[k].metrics.get("precision") != "year"
    ]
    dates = [k for k, r in table.results.items() if r.metrics.get("precision") and r.metrics["count"]]
    a, b = st.columns(2)
    with a, st.container(border=True):
        if dates:
            st.subheader("기간별 추이")
            period_plot(table, dates[0], "view_summary_period")
        elif numbers:
            header("수치 분포", "구간을 선택하면 해당 원본 행을 볼 수 있습니다.")
            col = st.selectbox("수치", numbers, label_visibility="collapsed")
            show(build(table.clean[col], "histogram", config), table.raw, "overview_hist")
        else:
            header("의미 유형 구성", "열 수 기준")
            st.plotly_chart(
                bars(pl.Series([LABELS[k] for k in table.types.values()]), config).fig, theme=None
            )
    with b, st.container(border=True):
        if categories:
            header("범주별 빈도", "결측 제외 · 빈도가 높은 순")
            name = st.selectbox("범주", categories, label_visibility="collapsed")
            show(bars(table.clean[name], config), table.raw, "overview_category")
        else:
            header("열별 결측 수", "결측이 많은 순 · 상위 10개 열")
            missing = sorted(table.profiles.items(), key=lambda it: -it[1].missing)[:10]
            st.plotly_chart(
                style(
                    go.Figure(
                        go.Bar(
                            y=[k for k, p in missing], x=[p.missing for k, p in missing], orientation="h"
                        )
                    ),
                    340,
                ),
                theme=None,
            )
    with st.expander("품질 점수와 계산 근거", expanded=True):
        st.caption(
            "자료가 얼마나 잘 채워져 있고 형식이 일정한지 보는 점수입니다. 날짜 해석이나 단위가 실제로 맞는지도 확인하세요."
        )
        st.dataframe(quality_rows(table), hide_index=True)
    st.caption(
        "고유값은 중복을 한 번만 센 값의 종류 수입니다. 중앙값은 작은 값부터 정렬했을 때 한가운데에 있는 값입니다."
    )
    st.dataframe(summary(table), hide_index=True)
