import logging
import sqlite3
from pathlib import Path

import plotly.io as pio
import polars as pl
import streamlit as st

from autoeda import __version__
from autoeda.loaders import Source, check_size, derived, fresh, image_folder, read_csv
from autoeda.loaders.mcp import DOCUMENTS, TITLES, locate, read_documents, snapshot
from autoeda.routing import train_model
from autoeda.services.pipeline import analyze, audit, run
from autoeda.services.store import History
from autoeda.settings import configure, home
from autoeda.ui.overview import corpus, overview
from autoeda.vision import local_root

PAGES = {
    "home": "전체 현황",
    "import": "자료 불러오기",
    "overview": "테이블 요약",
    "explorer": "데이터 탐색",
    "schema": "유형 검토",
    "quality": "데이터 품질",
    "numeric": "수치 분석",
    "category": "범주 분석",
    "text": "텍스트 분석",
    "image": "이미지 분석",
    "time": "시계열",
    "relationships": "관계 분석",
    "statistics": "통계 검정",
    "outliers": "이상치 탐지",
    "sql": "SQL 작업실",
    "reports": "보고서",
    "settings": "설정",
}
STATE = st.session_state
ERRORS = (OSError, ValueError, sqlite3.Error, pl.exceptions.PolarsError, MemoryError)


def refresh(name=None, page="overview"):
    STATE.nav = (name, page)
    st.rerun()


def add(additions: dict[str, Source], config, history, *, page="overview"):
    tables = STATE.tables.copy()
    first = None
    feedback = history.feedback()
    model = train_model(feedback) if feedback else None
    for name, source in additions.items():
        if not source.frame.width:
            raise ValueError("열이 없습니다.")
        title = fresh(name, tables)
        first = first or title
        tables[title] = analyze(source, config, model=model)
    audit(tables, config, history)
    STATE.tables = tables
    refresh(first, page)


def reset_views():
    for k in list(STATE):
        if isinstance(k, str) and k.startswith(
            ("text_", "image_", "stat_", "sql_", "report_", "rel_", "view_", "out_")
        ):
            del STATE[k]


def connect(config, history):
    root, checks = locate()
    with st.spinner("로컬 MCP 사본을 열고 문서 수와 재무 단위를 검증하고 있습니다."):
        sources, meta = snapshot(root, checks)
        if any(t.source.origin != "MCP 사본" for k, t in STATE.tables.items() if k in sources):
            raise ValueError("같은 이름의 표가 열려 있습니다. 새 탭에서 예시 사본을 여세요.")
        tables = run(sources, config, history=history)
    STATE.tables = {**STATE.tables, **tables}
    STATE.meta = meta
    STATE.root = root


def load_page(config, history):
    st.caption("기존 테이블은 이 브라우저 세션에 남습니다. 새 자료는 별도 테이블로 추가됩니다.")
    csv, image, mcp = st.tabs(["CSV 파일", "이미지 폴더", "MCP 예시 사본"])
    with mcp:
        st.write(
            "뉴스·논문·특허 원문과 기업 연결표를 추가할 수 있습니다. 조건을 비우면 해당 표의 전체 행을 읽습니다."
        )
        if st.button("기본 테이블 6개 다시 읽기" if STATE.meta else "MCP 사본 연결"):
            connect(config, history)
            refresh("monthly", "home")
        if STATE.meta:
            kind = st.selectbox("자료", list(DOCUMENTS), format_func=TITLES.__getitem__)
            _, body, period = DOCUMENTS[kind]
            scope = STATE.meta["ranges"].get(kind)
            years = list(range(int(str(scope[1])[:4]), int(str(scope[0])[:4]) - 1, -1)) if scope else []
            year = (
                st.selectbox("연도", [None, *years], format_func=lambda y: str(y or "전체 연도"))
                if period
                else None
            )
            term = st.text_input("제목 포함 검색어", max_chars=128).strip() if body else ""
            full = st.checkbox("본문·초록 및 세부 항목 포함") if body else False
            if full:
                st.caption(
                    "원문을 포함하면 메모리 사용량과 분석 시간이 늘어납니다. 필요한 기간을 선택하세요."
                )
            if st.button("분석에 추가", type="primary", key="load_doc"):
                with st.spinner("로컬에서 전체 조건에 해당하는 자료를 읽고 있습니다."):
                    src = read_documents(STATE.root, kind, year=year, term=term, full_text=full)
                    if src.frame.height:
                        add({kind: src}, config, history)
                    else:
                        st.info("선택한 조건에 맞는 문서가 없습니다.")
        else:
            st.info(
                "MCP_DATA_DIR에 test.sqlite, companies.sqlite를 두고 MCP_FINANCE_CHECKS에 단위 검증 파일을 지정하세요."
            )
    with csv:
        uploads = st.file_uploader(
            "여러 CSV를 한 번에 선택할 수 있습니다.", ["csv", "tsv", "txt"], accept_multiple_files=True
        )
        a, b = st.columns(2)
        encoding = a.selectbox(
            "문자 인코딩",
            ["auto", "utf-8-sig", "cp949", "cp1252"],
            format_func={
                "auto": "자동",
                "utf-8-sig": "UTF-8",
                "cp949": "한국어 · CP949",
                "cp1252": "서유럽어 · CP1252",
            }.__getitem__,
            help="한글이나 단위 기호가 깨질 때 파일을 저장한 문자 형식을 직접 선택하세요.",
        )
        seps = {"자동": None, "쉼표": ",", "탭": "\t", "세미콜론": ";", "세로선": "|"}
        sep = b.selectbox("구분자", list(seps))
        folder = st.text_input("이미지 기준 폴더 · 선택 사항", placeholder="로컬 절대 경로")
        cache = st.checkbox("Parquet 캐시 저장 · 입력값 포함")
        if st.button("CSV 분석", type="primary", disabled=not uploads):
            check_size(sum(u.size for u in uploads), config)
            base = local_root(Path(folder)) if folder else None
            loaded: dict[str, Source] = {}
            for upload in uploads:
                src = read_csv(
                    upload.getvalue(),
                    config,
                    folder=base,
                    cache=home() / "cache" if cache else None,
                    separator=seps[sep],
                    encoding=encoding,
                )
                loaded[fresh(Path(upload.name).stem, loaded)] = src
            add(loaded, config, history)
    with image:
        folder_name = st.text_input("이미지 폴더의 전체 경로")
        if st.button("폴더 열기", type="primary", disabled=not folder_name):
            add(
                {"images": image_folder(Path(folder_name), config.max_images)},
                config,
                history,
                page="image",
            )


def screen(name, page, config, history):
    tables = STATE.tables
    if page != "reports":
        STATE.pop("report_file", None)
        STATE.pop("report_corpus", None)
    if page == "home" and STATE.meta:
        chosen = corpus(tables, STATE.meta)
        if chosen:
            kind, year, month = chosen
            doc = read_documents(STATE.root, kind, year=year, month=month, full_text=True)
            add({kind: doc}, config, history, page="explorer")
        return
    if page == "import" or (not name and page != "settings"):
        st.title("자료 불러오기")
        load_page(config, history)
        return
    if page == "settings":
        from autoeda.ui.views import settings

        settings(config, history)
        return
    table = tables[name]
    st.title(PAGES[page])
    if page == "sql":
        from autoeda.ui.sql_page import render

        output = render({k: t.clean for k, t in tables.items()}, history.path)
        if output:
            key, frame = output
            result = STATE.sql_result
            contract = {
                alias: tables[src].profiles[col].semantic for alias, (src, col) in result.lineage.items()
            }
            scope = "SQL 결과"
            if result.limit is not None:
                scope += f" · LIMIT {result.limit}"
            if result.offset:
                scope += f" · OFFSET {result.offset}"
            literals = frozenset(
                alias
                for alias, (src, col) in result.lineage.items()
                if tables[src].profiles[col].literal
            )
            src = derived(
                frame,
                f"{scope} · {STATE.sql_last}",
                contract=contract,
                origin="SQL 원본 표",
                literal_columns=literals,
            )
            add({key: src}, config, history)
        return
    st.caption(
        f"{name}  /  {table.raw.height:,}행 × {table.raw.width:,}열  /  {table.source.description[:160]}".replace(
            "!", "\\!"
        ).replace("[", "\\[")
    )
    if table.source.literal_columns and page in ("home", "overview", "quality", "schema"):
        st.caption(
            "코드로 쓰일 수 있는 NA 등의 표기를 그대로 둔 열입니다. 유형 검토에서 변경할 수 있습니다."
        )
        st.text(", ".join(sorted(table.source.literal_columns)))
    if page in ("home", "overview"):
        overview(table, config)
    elif page in {"relationships", "statistics", "outliers"}:
        from autoeda.ui.stat_pages import render as stat_view

        stat_view(page, table.raw, table.clean, table.types)
    else:
        from autoeda.ui.views import render as view

        additions = view(page, table, config, history, name)
        if additions:
            add(additions, config, history)


def main():
    st.set_page_config(
        page_title="AutoEDA · 로컬 데이터 분석", layout="wide", page_icon=":material/analytics:"
    )
    pio.templates.default = "plotly_white"
    st.html("""<style>
    .stMainBlockContainer{padding:3.4rem 3.5vw 4rem;max-width:1550px}
    [data-testid=stSidebarContent]{background:#eff4f1}
    [data-testid=stSidebarUserContent]{padding-top:.2rem}
    [data-testid=stMetricValue]{font-size:clamp(1.12rem,1.85vw,1.85rem);font-weight:650;letter-spacing:-.025em}
    [data-testid=stMetricLabel]{color:#53716c}
    [data-testid=stVerticalBlockBorderWrapper]{background:white}
    [data-testid=stSidebar] [role=radiogroup]{gap:3px}
    [data-testid=stSidebar] [role=radiogroup] label{padding:2px 5px}
    [data-testid=stSidebar] label:has(input:checked){background:#dcebe4;border-radius:6px}
    h1{letter-spacing:-.04em;font-size:1.9rem!important}
    h3{letter-spacing:-.025em;font-size:1.14rem!important}
    @media(max-width:740px){.stMainBlockContainer{padding:3rem 1rem}}
    </style>""")
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
    config = STATE.setdefault("config", configure())
    history = History(home() / "history.sqlite")
    if "tables" not in STATE:
        STATE.tables = {}
        STATE.meta = {}
        if st.query_params.get("source") == "mcp":
            try:
                connect(config, history)
            except (*ERRORS, KeyError, TypeError) as exc:
                st.error(f"MCP 사본을 확인하세요. {exc}")
        if not STATE.tables:
            STATE.page = "import"
    if "nav" in STATE:
        new_name, STATE.page = STATE.pop("nav")
        if new_name:
            STATE.current = new_name
        reset_views()
    with st.sidebar:
        st.markdown("## :material/analytics: AutoEDA")
        st.caption(f"LOCAL WORKSPACE   /   v{__version__}")
        name = None
        if STATE.tables:
            labels = {
                n: f"{TITLES.get(n, n) if t.source.origin == 'MCP 사본' else n}  ·  {t.raw.height:,}"
                for n, t in STATE.tables.items()
            }
            name = st.selectbox(
                "분석 테이블",
                list(STATE.tables),
                format_func=labels.__getitem__,
                key="current",
                on_change=lambda: STATE.update(page="overview"),
            )
        if STATE.get("active") != name:
            reset_views()
            STATE.active = name
        page = st.radio(
            "분석 메뉴",
            list(PAGES),
            format_func=PAGES.__getitem__,
            key="page",
            label_visibility="collapsed",
        )
        st.caption("로컬 분석  ·  외부 API 사용 안 함")
    try:
        screen(name, page, config, history)
    except ERRORS as exc:
        logging.warning("Page %s failed: %s", page, type(exc).__name__)
        st.error(
            "메모리가 부족합니다. 조회 범위를 줄여 주세요." if isinstance(exc, MemoryError) else str(exc)
        )
