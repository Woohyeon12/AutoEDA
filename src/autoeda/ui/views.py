import json
from dataclasses import replace

import plotly.graph_objects as go
import polars as pl
import streamlit as st

from autoeda.analyzers.values import frequency, suggestions, unpack
from autoeda.domain import CATEGORIES, NUMERIC
from autoeda.loaders import derived, fresh
from autoeda.quality import missing_mask
from autoeda.reporting import LABELS, export, quality_rows, summary
from autoeda.routing import SEMANTICS, train_model
from autoeda.services.pipeline import analyze, audit, run
from autoeda.settings import home
from autoeda.ui.app import STATE, refresh
from autoeda.ui.overview import metrics, period_plot, rows, show
from autoeda.visualization.charts import LABELS as CHARTS
from autoeda.visualization.charts import build, style


def settings(config, history):
    st.title("설정")
    st.caption("설정 변경은 현재 세션에 적용됩니다. 기본값은 configs 폴더의 YAML 파일에서 관리합니다.")
    with st.form("config_form"):
        a, b = st.columns(2)
        top = a.slider("상위 범주 수", 3, 100, config.top_n)
        count = b.slider("기본 추천 그래프 수", 3, 5, config.default_charts)
        words = st.text_area("불용어 · 쉼표로 구분", ", ".join(config.stopwords))
        weights = {
            k: col.number_input(k, min_value=1.0, value=float(config.weights[k]))
            for col, k in zip(st.columns(5), config.weights)
        }
        if st.form_submit_button("다시 분석"):
            cfg = config.model_copy(
                update={
                    "top_n": top,
                    "default_charts": count,
                    "weights": weights,
                    "stopwords": [s.strip() for s in words.split(",") if s.strip()],
                }
            )
            STATE.tables = run(
                {k: t.source for k, t in STATE.tables.items()},
                cfg,
                history=history,
                overrides={k: t.overrides for k, t in STATE.tables.items()},
            )
            STATE.config = cfg
            refresh(page="settings")
    st.subheader("이 PC의 분석 기록")
    st.caption(
        "최근 50회 · 표 이름과 스키마, 특성값 피드백, 저장한 SQL은 이 PC에 남습니다. 원본 캐시는 CSV를 가져올 때 선택합니다."
    )
    st.code(str(home()))
    st.dataframe(history.recent(), hide_index=True)
    st.caption(f"로지스틱 회귀 재학습에 사용되는 교정 표본 {len(history.feedback())}개")
    with st.expander("저장 항목 정리"):
        options = st.multiselect("삭제 대상", ["분석 이력", "교정 표본", "Parquet 캐시"])
        confirm = st.checkbox("선택 항목을 복구할 수 없음을 확인했습니다.")
        if st.button("선택 항목 삭제", disabled=not (options and confirm)):
            if "분석 이력" in options:
                history.query("DELETE FROM runs")
            if "교정 표본" in options:
                history.query("DELETE FROM feedback")
            cache = home() / "cache"
            if "Parquet 캐시" in options and not cache.is_symlink() and not cache.is_junction():
                for path in cache.glob("*.parquet"):
                    if path.stem[:64].isalnum() and len(path.stem) > 64:
                        path.unlink(missing_ok=True)
            st.rerun()


def explorer(t):
    a, b = st.columns(2)
    raw = a.radio("보기", ["원본", "분석용 변환"], horizontal=True) == "원본"
    col = b.selectbox("검색할 열", t.raw.columns)
    field = fresh("원본 행", t.raw.columns)
    frame = (t.raw if raw else t.clean).with_row_index(field, offset=1)
    term = st.text_input("포함 검색 · 일반 문자열")
    if term:
        st.caption(
            "이 검색은 현재 미리보기에만 적용됩니다. 분석 범위를 변경하려면 SQL에서 조건을 적용해 새 표를 만드세요."
        )
        frame = frame.filter(
            pl.col(col).cast(pl.String).str.to_lowercase().str.contains(term.lower(), literal=True)
        )
    page = st.number_input(
        f"{frame.height:,}행 · 500행씩 보기", 1, max(1, (frame.height + 499) // 500), 1
    )
    st.dataframe(frame.slice((page - 1) * 500, 500), hide_index=True, height=470)
    if t.types[col] in {"json", "list"}:
        parts = unpack(t.clean[col], t.types[col])
        st.dataframe(parts.head(100), hide_index=True)
        if "element" in parts:
            st.dataframe(frequency(parts["element"], 20), hide_index=True)
        if parts.width and st.button("펼친 필드로 새 테이블 만들기"):
            return {"expanded": derived(parts, "구조화 열 · " + col)}
    if t.types[col] == "mixed":
        m = t.results[col].metrics
        st.caption(f"표본 {m['sample']}개 · JSON으로 해석 가능한 기본 유형과 일반 문자열")
        st.bar_chart(m["types"])


def schema_view(t, config, history, name):
    st.dataframe(summary(t), hide_index=True)
    st.caption(
        "신뢰도는 프로그램이 이 열을 해당 유형으로 본 정도입니다. 규칙에 미리 정한 값 또는 모델의 예측 확률로 표시합니다. 원본은 유지합니다."
    )
    col = st.selectbox("검토할 열", list(t.types))
    p = t.profiles[col]
    st.write(p.reason)
    literal = st.checkbox(
        "이 열에서 NA, -, null 같은 표기와 빈 목록을 실제 값으로 유지",
        value=p.literal,
        key="view_literal_" + col,
        help="지역 코드나 빈 주문 목록처럼 값 자체에 의미가 있는 경우 사용하세요. 실제 NULL, 빈 문자열, 공백은 계속 결측입니다.",
    )
    a, b = st.columns(2)
    a.dataframe(
        [{"후보": LABELS[k], "신뢰도(%)": round(v * 100, 2)} for k, v in p.candidates.items()],
        hide_index=True,
    )
    b.dataframe(t.raw.select(col).head(8), hide_index=True)
    with st.expander("유형을 판단할 때 사용한 정보"):
        st.json(p.features)
    if config.thresholds[2] <= p.confidence < config.thresholds[1]:
        for option in list(p.candidates)[:2]:
            alternative = analyze(
                derived(t.raw.select(col), "유형 비교", literal_columns=t.source.literal_columns),
                config,
                overrides={col: option},
            )
            st.markdown("**" + LABELS[option] + "**")
            st.json(alternative.results[col].metrics, expanded=1)
    options = [None, *SEMANTICS]
    selected = st.selectbox(
        "분석 유형",
        options,
        index=options.index(p.semantic),
        format_func=lambda k: LABELS.get(k, "자동 판별"),
    )
    save = st.checkbox("교정한 열의 특성값과 유형을 로컬 학습에 사용", disabled=selected is None)
    if st.button("적용", type="primary"):
        overrides = t.overrides.copy()
        if not selected or (literal != p.literal and selected == p.semantic and col not in overrides):
            overrides.pop(col, None)
        else:
            overrides[col] = selected
            if save:
                history.correct(p.features, selected)
        literals = t.source.literal_columns
        source = replace(t.source, literal_columns=literals | {col} if literal else literals - {col})
        STATE.tables[name] = analyze(
            source, config, overrides=overrides, model=train_model(history.feedback())
        )
        audit(STATE.tables, config, history)
        refresh(name, "schema")


def quality(t):
    q = t.quality
    metrics(t)
    st.caption(
        "결측은 값이 비어 있다는 뜻입니다. 값은 있어도 날짜나 숫자 등으로 읽을 수 없으면 분석에서 제외합니다. "
        "‘원본 검토’로 표시한 값은 그대로 두고 확인을 권합니다."
    )
    st.dataframe(quality_rows(t), hide_index=True)
    if q["issues"]:
        st.dataframe(
            q["issues"],
            hide_index=True,
            column_config={
                "column": "열",
                "status": "처리",
                "code": None,
                "count": "건수",
                "detail": "근거",
            },
        )
    invalid = [p.name for p in t.profiles.values() if p.invalid]
    if invalid:
        st.subheader("형식·범위·파일 검사에서 제외된 값")
        field = st.selectbox("원본을 확인할 열", invalid)
        absent = missing_mask(t.raw.select(field), literal_columns=t.source.literal_columns)[field]
        rows(t.raw, (t.clean[field].is_null() & ~absent).arg_true().to_list())
    names = [p.name for p in t.profiles.values() if p.missing]
    if names:
        st.subheader("빈칸이 많은 열과 그 이유")
        st.dataframe(
            [
                {
                    "열": k,
                    **v,
                    "합계": sum(v.values()),
                    "비율(%)": round(100 * sum(v.values()) / len(t.raw), 2),
                }
                for k, v in q["missing"].items()
            ],
            hide_index=True,
            column_config={
                "null": "값 없음",
                "empty": "빈 문자열",
                "whitespace": "공백만 있음",
                "placeholder": "NA 등 대체 표기",
                "empty_list": "빈 목록",
            },
        )
        missing = missing_mask(t.raw.select(names), literal_columns=t.source.literal_columns)
        col = st.selectbox("결측 행 확인", names)
        with st.expander("해당 행 보기"):
            rows(t.raw, missing[col].arg_true().to_list())
        a, b = st.columns(2)
        with a:
            st.caption("주황색이 빈칸입니다. 처음 500행과 빈칸이 있는 열 중 처음 50개를 표시합니다.")
            block = missing.head(500).select(names[:50])
            mat = go.Heatmap(
                z=block.to_numpy().astype(int),
                x=block.columns,
                y=list(range(1, len(block) + 1)),
                colorscale=["#E9F1ED", "#DD844B"],
                zmin=0,
                zmax=1,
                showscale=False,
            )
            st.plotly_chart(style(go.Figure(mat)), theme=None)
        with b:
            st.caption(
                "두 열이 함께 비는 정도입니다. 1에 가까울수록 같은 행에서 함께 비고, −1에 가까울수록 한쪽만 비는 경향이 있습니다. 최대 100개 열을 표시합니다."
            )
            if q["missing_corr"]:
                x = list(q["missing_corr"])
                heat = go.Heatmap(
                    x=x,
                    y=x,
                    z=[list(v.values()) for v in q["missing_corr"].values()],
                    colorscale=["#E48152", "#FAFAF5", "#116B5A"],
                    zmin=-1,
                    zmax=1,
                )
                st.plotly_chart(style(go.Figure(heat)), theme=None)
            else:
                st.info("결측 여부가 일정합니다.")
        a, b = st.columns(2)
        a.caption("한 행에 빈칸이 몇 개 있나요?")
        a.dataframe(
            q["missing_by_row"],
            hide_index=True,
            column_config={"count": "빈칸 수", "rows": "해당 행 수"},
        )
        b.caption("동시에 비어 있는 열 · 상위 20개 패턴")
        b.dataframe(
            q["missing_patterns"],
            hide_index=True,
            column_config={"columns": "함께 비는 열", "rows": "해당 행 수"},
        )
    if q["duplicates"]:
        with st.expander("중복 그룹 원본 · 첫 행 포함"):
            rows(t.raw, t.raw.is_duplicated().arg_true().to_list())


def category(t, col, config):
    series = t.clean[col]
    st.dataframe(
        frequency(series).head(1000),
        hide_index=True,
        column_config={
            "value": "항목",
            "count": "행 수",
            "percent": "비중(%)",
            "cumulative": "누적 비중(%)",
        },
    )
    st.caption(
        f"빈칸을 제외하고 자주 나오는 순서로 최대 1,000개를 표시합니다. 누적 비중은 위에서부터 해당 행까지 비중을 더한 값입니다. {config.rare_pct}% 미만은 드문 항목으로 봅니다."
    )
    if series.dtype == pl.String:
        with st.expander("유사한 표기 검토 · 상위 160개 범주"):
            st.dataframe(suggestions(series), hide_index=True)
            mapping = st.text_area(
                "확인한 표기만 바꿀 사전 · 원본값을 키로 입력", value="{}", key=f"view_map_{col}"
            )
            if st.button("사전을 적용한 새 표 만들기"):
                changes = json.loads(mapping)
                if (
                    not isinstance(changes, dict)
                    or not changes
                    or not all(isinstance(v, str) and v for v in changes.values())
                ):
                    raise ValueError("문자열로 구성한 JSON 객체를 입력하세요.")
                if not all(k in series for k in changes):
                    raise ValueError("해당 열에 없는 원본값이 있습니다.")
                return {
                    "normalized": derived(
                        t.raw.with_columns(series.replace(changes)), "표기 통합 · " + col
                    )
                }


def details(t, col, config):
    result = t.results[col]
    m = result.metrics
    st.caption(t.profiles[col].reason)
    if not result.charts:
        st.info("유효값이 부족합니다.")
        return
    st.caption(
        f"전체 {m['total']:,}행 중 {m['count']:,}행 분석 · 빈칸 {m['missing']:,}개 · 형식 등으로 제외 {m['invalid']:,}개"
    )
    if m.get("precision") == "year":
        st.caption("연도는 기록 시점입니다. 시계열 메뉴에서 연도별로 다른 열을 집계할 수 있습니다.")
    elif result.semantic_type in NUMERIC:
        labels = {
            "mean": "평균",
            "median": "중앙값",
            "min": "최솟값",
            "max": "최댓값",
            "std": "표준편차",
            "outliers": "이상치 후보 수",
        }
        st.dataframe([{label: m.get(k) for k, label in labels.items()}], hide_index=True)
        st.caption(
            "중앙값은 크기순으로 놓은 값의 가운데입니다. 표준편차가 클수록 값이 평균 주변에 넓게 퍼져 있습니다. 같은 단위끼리 비교하세요."
        )
        for warning in result.warnings:
            st.caption(warning)
    recommendations = result.charts
    with st.expander("세부 통계와 그래프 추천 근거"):
        if result.semantic_type in NUMERIC:
            st.write(
                "Q1과 Q3은 작은 값부터 각각 25%와 75% 지점의 값입니다. 두 값의 차이(IQR)는 가운데 절반이 차지하는 폭입니다."
            )
            st.write(
                "왜도는 어느 쪽 꼬리가 더 긴지, 첨도는 양 끝의 극단적인 값이 얼마나 두드러지는지 나타냅니다. 표본이 작으면 두 수치가 크게 흔들릴 수 있습니다."
            )
        names = {
            "sum": "합계",
            "mode": "가장 자주 나온 값",
            "q1": "하위 25% 지점(Q1)",
            "q3": "하위 75% 지점(Q3)",
            "iqr": "가운데 절반의 폭(IQR)",
            "variance": "분산",
            "skewness": "왜도",
            "kurtosis": "초과 첨도",
            "lower": "이상치 판정 하한",
            "upper": "이상치 판정 상한",
            "ci_low": "평균의 95% 신뢰구간 하한",
            "ci_high": "평균의 95% 신뢰구간 상한",
            "unique": "서로 다른 원본 값 수",
            "mean_length": "평균 글자 수",
            "max_length": "가장 긴 글자 수",
            "duplicates": "첫 행을 뺀 중복 수",
            "rare_categories": "드문 항목 수",
        }
        st.dataframe([{label: m[k] for k, label in names.items() if k in m}], hide_index=True)
        st.caption(
            "T 유형 · D 분포 · C 고유값·규모 · Q 품질 · R 가독성 · 가중치 " + str(config.chart_weights)
        )
        st.dataframe(list(recommendations), hide_index=True)
        st.json({k: v for k, v in m.items() if k != "top"}, expanded=False)
    options = [r["chart"] for r in recommendations]
    selected = st.multiselect(
        "표시할 그래프",
        options,
        default=options[: config.default_charts],
        format_func=CHARTS.__getitem__,
        key=f"view_charts_{col}",
    )
    for start in range(0, len(selected), 2):
        choices = selected[start : start + 2]
        for panel, key in zip(st.columns(len(choices)), choices):
            with panel, st.container(border=True):
                st.markdown("**" + CHARTS[key] + "**")
                show(build(t.clean[col], key, config), t.raw, "view_chart_" + key + col)
    with st.expander("그래프 입력 행 · 유효값 기준"):
        rows(t.raw, t.clean[col].is_not_null().arg_true().to_list())


def reports(t, config, name):
    if STATE.meta and st.button("MCP 전체 자료 요약 PDF 만들기"):
        from autoeda.reporting.corpus import corpus_pdf

        STATE.report_corpus = corpus_pdf({n: v.source for n, v in STATE.tables.items()}, STATE.meta)
    if STATE.get("report_corpus"):
        st.download_button(
            "MCP 전체 요약 PDF 저장", STATE.report_corpus, "AutoEDA-MCP.pdf", "application/pdf"
        )
    st.subheader("현재 테이블 보고서")
    st.caption(
        "CSV는 열별 통계표, PDF는 품질·분포 요약, HTML은 오프라인 대화형 그래프, JSON은 설정·근거와 추가 분석 결과를 담습니다. 표본값과 열 이름이 포함될 수 있습니다."
    )
    kind = st.radio("형식", ["pdf", "html", "csv", "json"], horizontal=True)
    if st.button("보고서 생성", type="primary"):
        extras = {
            k: STATE[k] for k in ("text_result", "stat_result", "image_result", "meta") if STATE.get(k)
        }
        STATE.report_file = (kind, export(kind, name, t, config, extras))
    cached = STATE.get("report_file")
    if cached and cached[0] == kind:
        st.download_button(f"{kind.upper()} 저장", cached[1], "AutoEDA." + kind)


def render(page, t, config, history, name):
    if page == "explorer":
        return explorer(t)
    if page == "schema":
        return schema_view(t, config, history, name)
    if page == "quality":
        return quality(t)
    if page == "reports":
        return reports(t, config, name)
    data_types = {
        "numeric": NUMERIC,
        "category": CATEGORIES | {"identifier", "email", "url"},
        "text": {"text"},
        "image": {"image"},
        "time": {"datetime", "time"},
    }
    choices = [
        k
        for k, v in t.types.items()
        if (v in data_types[page] or (page == "time" and t.results[k].metrics.get("precision")))
        and t.results[k].metrics["count"]
    ]
    if page == "text":
        choices += [
            s.name
            for s in t.clean
            if s.dtype == pl.String
            and t.types[s.name] in CATEGORIES
            and s.name not in choices
            and s.len() > s.null_count()
        ]
    if not choices:
        st.info(
            "이 유형의 유효한 열이 없습니다. 분석 테이블을 바꾸거나 유형 검토에서 분류를 수정하세요."
        )
        return
    col = st.selectbox("분석할 열", choices, key="view_" + page)
    if page == "text":
        from autoeda.ui.text_page import render as text_page

        text_page(t.clean[col].cast(pl.String), t.raw, config)
    elif page == "image":
        from autoeda.ui.image_page import render as image_page

        return image_page(t.source, col, config)
    else:
        if page == "time":
            period_plot(t, col, "view_period")
            if t.results[col].metrics["precision"] in {"date", "datetime"}:
                with st.expander("날짜별 유효 행 수 · 달력"):
                    show(build(t.clean[col], "calendar", config), t.raw, "view_calendar")
            return
        details(t, col, config)
        if page == "category":
            return category(t, col, config)
