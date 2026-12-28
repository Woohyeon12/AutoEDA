"""Build or edit a local query, inspect the joins and explicitly adopt a preview."""

import sqlite3
from pathlib import Path

import polars as pl
import streamlit as st

from autoeda.database.join_validator import JOIN_TYPES, JoinCheck, check_join
from autoeda.database.query import QueryResult, quote, run_query
from autoeda.database.relationship import Relationship, infer_relationships
from autoeda.database.saved import load_queries, save_query


def _example(tables: dict[str, pl.DataFrame]) -> str:
    if (
        "finance" in tables
        and "companies" in tables
        and {"stock_code", "year", "sales_million"}.issubset(tables["finance"].columns)
        and {"stock_code", "sector"}.issubset(tables["companies"].columns)
    ):
        return """SELECT f.year, c.sector, COUNT(*) AS company_count,
       AVG(f.sales_million) AS avg_sales_million
FROM finance AS f
JOIN companies AS c ON f.stock_code = c.stock_code
WHERE f.sales_million IS NOT NULL
GROUP BY f.year, c.sector
ORDER BY f.year DESC, avg_sales_million DESC"""
    needed = {
        "orders": {"customer_id", "product_id", "quantity"},
        "customers": {"customer_id", "region"},
        "products": {"product_id", "product_name", "price"},
    }
    if all(t in tables and cols.issubset(tables[t].columns) for t, cols in needed.items()):
        return """SELECT c.region, p.product_name,
       SUM(o.quantity) AS total_quantity,
       SUM(o.quantity * p.price) AS total_sales
FROM orders AS o
JOIN customers AS c ON o.customer_id = c.customer_id
JOIN products AS p ON o.product_id = p.product_id
GROUP BY c.region, p.product_name
ORDER BY total_sales DESC"""
    return f"SELECT * FROM {quote(next(iter(tables)))}"


def _inspect(check: JoinCheck) -> None:
    lhs, rhs = check.left, check.right
    st.text(f"{lhs.label} ↔ {rhs.label}   ·   {check.kind} JOIN")
    if not check.type_conflict:
        growth = f"{check.output_rows / lhs.rows:.2f}배" if lhs.rows else "기준 행 없음"
        st.caption(
            f"{check.cardinality}  ·  왼쪽 {lhs.rows:,}행 / 오른쪽 {rhs.rows:,}행  ·  "
            f"예상 {check.output_rows:,}행 ({growth})  ·  고유 키 {lhs.distinct:,}개 / {rhs.distinct:,}개"
        )
        if check.integrity is not None:
            st.caption(
                f"왼쪽 전체 {lhs.rows:,}행 중 {check.matched_left:,}행이 연결됐습니다. 연결할 값이 빈 행은 {lhs.nulls:,}개입니다. 값이 있는 행 중 연결되지 않은 비율은 {1 - check.integrity:.1%}입니다."
            )
    if check.warnings:
        st.warning("연결 결과를 확인하세요.")
        st.text("\n".join(check.warnings))
    else:
        st.success("키 중복이나 연결 누락이 없습니다.")


def _relationships(rels: list[Relationship]) -> None:
    if not rels:
        st.caption("공통 식별자를 찾지 못했습니다. 쿼리 만들기에서 키를 직접 선택할 수 있습니다.")
        return
    st.caption(
        "공통 식별자와 기간 열로 관계를 추정합니다. 한쪽 키가 고유하고 실제로 일치하는 행이 있어야 "
        "자동 선택합니다. 점수는 이름, 고유성, 일치율과 행 증가를 반영합니다."
    )
    rows = []
    for rel in rels:
        c = rel.check
        rows.append(
            {
                "왼쪽 키": c.left.label,
                "오른쪽 키": c.right.label,
                "추천 점수": round(100 * rel.score, 1) if rel.automatic else None,
                "이름 유사도": f"{rel.similarity:.0%}",
                "관계": "타입 충돌" if c.type_conflict else c.cardinality,
                "왼쪽 일치율": "—" if c.integrity is None else f"{c.integrity:.1%}",
                "예상 INNER 행": None if c.type_conflict else c.inner_rows,
            }
        )
    st.dataframe(rows, hide_index=True)
    with st.expander("후보별 중복과 누락 확인"):
        idx = st.selectbox(
            "관계 후보",
            range(len(rels)),
            key="sql_pair",
            format_func=lambda i: f"{rels[i].check.left.label} ↔ {rels[i].check.right.label}",
        )
        _inspect(rels[idx].check)
        st.caption(
            "왼쪽 일치율은 키 중 하나라도 NULL인 행을 뺀 뒤 오른쪽에 같은 키가 있는 행의 비율입니다."
        )


def _fields(tables: dict[str, pl.DataFrame], names: list[str]) -> list[str]:
    return [f"{quote(t)}.{quote(c)}" for t in names for c in tables[t].columns]


def _joins(tables: dict[str, pl.DataFrame], rels: list[Relationship]) -> tuple[str, list[str]]:
    base = st.selectbox("기준 테이블", list(tables), key="sql_base")
    targets = st.multiselect(
        "연결할 테이블 (선택 순서대로 JOIN)", [t for t in tables if t != base], key="sql_targets"
    )
    names = [base]
    source = f"FROM {quote(base)}"
    for target in targets:
        left = {f"{quote(t)}.{quote(c)}": (t, c) for t in names for c in tables[t].columns}
        right = {f"{quote(target)}.{quote(c)}": c for c in tables[target].columns}
        xs: list[str] = []
        ys: list[str] = []
        for rel in rels:
            a, b = rel.check.left, rel.check.right
            if a.table == target:
                a, b = b, a
            if rel.automatic and a.table in names and b.table == target and len(a.columns) > len(xs):
                xs = [f"{quote(a.table)}.{quote(col)}" for col in a.columns]
                ys = [f"{quote(target)}.{quote(col)}" for col in b.columns]
        first, second, third = st.columns([1, 2, 2])
        kind = first.selectbox("JOIN", JOIN_TYPES, key=f"sql_kind_{target}")
        x = second.multiselect("왼쪽 키", list(left), default=xs, key=f"sql_left_{names}_{target}")
        y = third.multiselect("오른쪽 키", list(right), default=ys, key=f"sql_right_{names}_{target}")
        if not x or len(x) != len(y) or len({left[col][0] for col in x}) != 1:
            st.info("왼쪽 한 표와 오른쪽 표에서 같은 개수의 키를 대응하는 순서대로 선택하세요.")
            return "", names
        check = check_join(
            tables, left[x[0]][0], [left[col][1] for col in x], target, [right[col] for col in y], kind
        )
        _inspect(check)
        conditions = " AND ".join(f"{lhs} = {rhs}" for lhs, rhs in zip(x, y))
        source += f"\n{kind} JOIN {quote(target)} ON {conditions}"
        names.append(target)
    return source, names


def _condition(clause: str, fields: list[str]) -> str:
    first, second, third = st.columns([2, 1, 2])
    field = first.selectbox(clause, fields, index=None, placeholder="조건 없음", key=f"sql_{clause}")
    if not field:
        return ""
    ops = ["=", "!=", ">", ">=", "<", "<=", "IS NULL", "IS NOT NULL"]
    if clause == "WHERE":
        ops.append("LIKE")
    op = second.selectbox("비교", ops, key=f"sql_op_{clause}")
    condition = f"\n{clause} {field} {op}"
    if op.startswith("IS "):
        return condition
    value = third.text_input("값", key=f"sql_value_{clause}").replace("'", "''")
    return f"{condition} '{value}'"


def _builder(tables: dict[str, pl.DataFrame], rels: list[Relationship]) -> str:
    st.caption("키는 선택한 순서대로 연결합니다. 예상 행 수는 필터와 집계 전 각 원본 표 쌍 기준입니다.")
    source, names = _joins(tables, rels)
    if not source:
        return ""
    fields = _fields(tables, names)
    numeric = [
        f"{quote(t)}.{quote(c)}"
        for t in names
        for c, dtype in tables[t].schema.items()
        if dtype.is_numeric()
    ]
    calculation = ""
    if numeric and st.checkbox("계산 열 추가", key="sql_calc"):
        a, op, b, output = st.columns([3, 1, 3, 2])
        x = a.selectbox("첫째 열", numeric, key="sql_x")
        sign = op.selectbox("연산", ["*", "+", "-", "/"], key="sql_sign")
        y = b.selectbox("둘째 열", numeric, key="sql_y")
        name = output.text_input("열 이름", "계산값", key="sql_calc_name").strip() or "계산값"
        expr = f"({x} {sign} {y})"
        calculation = f"{expr} AS {quote(name)}"
        numeric.append(expr)
    where = _condition("WHERE", fields)
    options = ["COUNT(*)"] + [
        f"{op}({col})"
        for op in ("SUM", "AVG", "COUNT", "MIN", "MAX")
        for col in (numeric if op in ("SUM", "AVG") else fields)
    ]
    aggregates = st.multiselect("집계식", options, key="sql_agg", placeholder="집계 없이 조회")
    group = ""
    having = ""
    if aggregates:
        selected = st.multiselect("그룹 기준 (GROUP BY)", fields, key="sql_group")
        if selected:
            group = "\nGROUP BY " + ", ".join(selected)
        having = _condition("HAVING", aggregates)
        projection = selected + aggregates
        sort_options = projection
    else:
        selected = st.multiselect("표시할 열", fields, placeholder="전체 열", key="sql_projection")
        projection = (selected or ["*"]) + ([calculation] if calculation else [])
        sort_options = fields
    a1, a2, a3 = st.columns([3, 1, 1])
    sort = a1.selectbox(
        "정렬 (ORDER BY)", sort_options, index=None, placeholder="정렬 없음", key="sql_sort"
    )
    direction = a2.selectbox("순서", ["ASC", "DESC"], key="sql_direction")
    count = a3.number_input("최대 행", 1, 100_000, value=None, placeholder="제한 없음", key="sql_limit")
    order = f"\nORDER BY {sort} {direction}" if sort else ""
    limit = f"\nLIMIT {count}" if count else ""
    return f"SELECT {', '.join(projection)}\n{source}{where}{group}{having}{order}{limit}"


def _edit(sql: str) -> None:
    st.session_state.sql_mode = "SQL 편집기"
    st.session_state.sql_editor = sql


def _workspace(tables: dict[str, pl.DataFrame], db_path: Path, rels: list[Relationship]) -> str:
    try:
        saved = load_queries(db_path)
        if saved:
            col, btn = st.columns([3, 1], vertical_alignment="bottom")
            name = col.selectbox("저장한 쿼리", list(saved), key="sql_saved")
            btn.button("편집기로 불러오기", key="sql_load", on_click=_edit, args=(saved[name],))
    except (OSError, sqlite3.Error) as exc:
        st.warning(f"저장 목록을 읽을 수 없습니다. {exc}")
    mode = st.radio("작성 방식", ["SQL 편집기", "쿼리 만들기"], horizontal=True, key="sql_mode")
    if mode == "쿼리 만들기":
        sql = _builder(tables, rels)
        if not sql:
            return ""
        st.code(sql, language="sql")
        st.button("생성한 SQL 편집", key="sql_copy", on_click=_edit, args=(sql,))
        return sql
    st.session_state.setdefault("sql_editor", st.session_state.get("sql_draft", _example(tables)))
    draft = st.text_area("SQL", key="sql_editor", height=220, max_chars=16384)
    st.session_state.sql_draft = draft
    return draft


def render(tables: dict[str, pl.DataFrame], db_path: Path) -> tuple[str, pl.DataFrame] | None:
    if not tables:
        st.info("조회할 테이블을 먼저 불러오세요.")
        return None
    state = st.session_state
    previous: dict[str, pl.DataFrame] = state.get("sql_snapshot", {})
    if previous.keys() != tables.keys() or any(
        f.schema != previous[t].schema or not f.equals(previous[t]) for t, f in tables.items()
    ):
        state.sql_snapshot = {t: f.clone() for t, f in tables.items()}
        state.sql_relations = infer_relationships(tables)
        state.pop("sql_result", None)

    with st.expander("등록 테이블과 열"):
        for t, frame in tables.items():
            st.text(f"{t}  ·  {frame.height:,}행")
            st.code(", ".join(f"{quote(c)} {dt}" for c, dt in frame.schema.items()), language="sql")
    if len(tables) > 1:
        _relationships(state.sql_relations)
    sql = _workspace(tables, db_path, state.sql_relations)
    st.caption(
        "등록한 표만 단일 SELECT로 조회합니다. 복합 키는 ON 조건의 등식을 AND로 잇거나 "
        "두 표에 대해 USING (키1, 키2)를 사용하세요. 결과가 10만 행 또는 64 MiB를 넘으면 중단합니다."
    )
    if state.get("sql_last") != sql:
        state.pop("sql_result", None)
    if st.button("검증 및 미리보기", key="sql_preview", type="primary", disabled=not sql):
        state.pop("sql_result", None)
        try:
            state.sql_result = run_query(tables, sql)
            state.sql_last = sql
        except ValueError as exc:
            st.error("SQL 검증 또는 실행에 실패했습니다.")
            st.text(str(exc))
    if "sql_result" not in state:
        return None
    result: QueryResult = state.sql_result
    if result.joins and state.sql_mode == "SQL 편집기":
        st.caption("연결 검증은 필터와 집계 전에 각 원본 테이블 쌍을 독립적으로 비교합니다.")
        for check in result.joins:
            _inspect(check)
    frame = result.frame
    st.subheader(f"조회 결과 · {frame.height:,}행 × {frame.width:,}열")
    st.dataframe(frame.head(100), hide_index=True)
    st.caption(
        "분석용 변환 표를 조회합니다. 형식 오류로 제외된 값은 NULL입니다. 미리보기는 처음 100행이며 분석 범위는 SQL 결과 전체입니다."
    )
    if result.limit is not None or result.offset:
        st.warning(
            "LIMIT 또는 OFFSET이 적용된 결과입니다. 전체 자료를 분석하려면 행 제한을 제거하고 다시 조회하세요."
        )
    col, btn = st.columns([3, 1], vertical_alignment="bottom")
    title = col.text_input("쿼리 저장 이름", key="sql_save_name")
    if btn.button("SQL 저장", key="sql_save"):
        try:
            save_query(db_path, title, sql)
            st.rerun()
        except (ValueError, OSError, sqlite3.Error) as exc:
            st.error(str(exc))
    col, btn = st.columns([3, 1], vertical_alignment="bottom")
    name = col.text_input("새 테이블 이름", value="query_result", key="sql_output").strip()
    if btn.button("분석에 추가", key="sql_use", disabled=frame.is_empty()):
        if not name or "\0" in name or name.lower() in {t.lower() for t in tables}:
            st.error("기존 테이블과 다른 이름을 입력하세요.")
        else:
            return name, frame
    return None
