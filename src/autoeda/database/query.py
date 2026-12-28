"""A deliberately small SELECT dialect. Only validated, re-rendered SQL reaches DuckDB."""

from dataclasses import dataclass
from threading import Timer

import duckdb
import polars as pl
import pyarrow as pa
import sqlglot
from sqlglot import exp

from .join_validator import JOIN_TYPES, JoinCheck, check_join

MAX_ROWS = 100_000
MAX_BYTES = 64 * 1024 * 1024
_ALLOWED = frozenset(
    """
    select from table tablealias identifier column star alias distinct join where having group
    order ordered limit offset literal null boolean paren and or not eq neq gt gte lt lte is
    between in like ilike add sub mul div mod neg case if coalesce nullif sum avg min max
    count median stddev stddevpop stddevsamp variance variancepop round abs ceil floor sqrt
    lower upper trim length substring year month day cast trycast datatype
""".split()
)


@dataclass(frozen=True)
class QueryResult:
    frame: pl.DataFrame
    joins: list[JoinCheck]
    lineage: dict[str, tuple[str, str]]
    limit: int | None
    offset: int


def quote(name: str) -> str:
    return '"' + name.replace('"', '""') + '"'


def _select(sql: str) -> exp.Select:
    if len(sql) > 16_384 or "\0" in sql:
        raise ValueError("SQL은 16,384자까지 입력할 수 있으며 NUL 문자는 사용할 수 없습니다.")
    statements = sqlglot.parse(sql, read="duckdb")
    if len(statements) != 1 or not isinstance(statements[0], exp.Select):
        raise ValueError("등록한 테이블을 조회하는 SELECT 문 하나만 실행할 수 있습니다.")
    tree = statements[0]
    for i, node in enumerate(tree.walk()):
        if i > 600 or node.key not in _ALLOWED or (node is not tree and isinstance(node, exp.Select)):
            raise ValueError(f"지원하지 않는 SQL 구문 또는 함수입니다 ({node.key}).")
        if isinstance(node, exp.Table) and (
            not isinstance(node.this, exp.Identifier) or node.db or node.catalog
        ):
            raise ValueError("스키마, 파일 및 테이블 함수는 사용할 수 없습니다.")
        if isinstance(node, exp.TableAlias) and node.columns:
            raise ValueError("테이블 별칭에서 열 이름을 바꿀 수 없습니다.")
        if isinstance(node, exp.DataType) and node.sql(dialect="duckdb") not in {
            "INT",
            "BIGINT",
            "FLOAT",
            "DOUBLE",
            "DATE",
            "TIMESTAMP",
            "TEXT",
            "VARCHAR",
            "BOOLEAN",
        }:
            raise ValueError("변환할 수 없는 타입입니다.")
    if not tree.args.get("from_"):
        raise ValueError("FROM 뒤에 등록한 테이블 이름을 입력하세요.")
    if sum(1 for _ in tree.find_all(exp.Table)) != 1 + len(tree.args.get("joins", [])):
        raise ValueError("FROM과 JOIN에 등록된 테이블만 사용할 수 있습니다.")
    return tree


def _resolve(name: str, options: list[str]) -> str:
    matches = [n for n in options if name.lower() == n.lower()]
    if len(matches) != 1:
        raise ValueError(f"이름이 없거나 모호합니다 · {name}")
    return matches[0]


def _join_keys(join: exp.Join, aliases: dict[str, str]) -> tuple[str, list[str], list[str]]:
    using = join.args.get("using")
    if using and len(aliases) == 1:
        keys = [item.name for item in using]
        return next(iter(aliases.values())), keys, keys
    alias = join.this.alias_or_name.lower()
    left_alias = ""
    left: list[str] = []
    right: list[str] = []
    pending = [join.args.get("on")]
    while pending:
        node = pending.pop()
        if node is not None:
            node = node.unnest()
        if isinstance(node, exp.And):
            pending.extend((node.right, node.left))
            continue
        if not isinstance(node, exp.EQ):
            raise ValueError("JOIN은 ON a.키 = b.키 등식을 AND로 연결하세요.")
        a, b = node.left.unnest(), node.right.unnest()
        if not isinstance(a, exp.Column) or not isinstance(b, exp.Column):
            raise ValueError("JOIN 키는 열 이름이어야 합니다.")
        if a.table.lower() == alias:
            a, b = b, a
        if a.table.lower() not in aliases or b.table.lower() != alias:
            raise ValueError("ON 조건의 양쪽 키에 테이블 이름 또는 별칭을 붙여 주세요.")
        if left_alias and left_alias != a.table.lower():
            raise ValueError("복합 키는 같은 두 테이블 사이에서만 비교할 수 있습니다.")
        left_alias = a.table.lower()
        left.append(a.name)
        right.append(b.name)
    return aliases[left_alias], left, right


def _prepare(
    tables: dict[str, pl.DataFrame], tree: exp.Select
) -> tuple[dict[str, str], list[JoinCheck]]:
    source = tree.args["from_"].this
    aliases = {source.alias_or_name.lower(): _resolve(source.name, list(tables))}
    checks = []
    for join in tree.args.get("joins", []):
        kind = join.side or join.kind or "INNER"
        if kind not in JOIN_TYPES or join.method or join.kind not in ("", "INNER", "OUTER"):
            raise ValueError("INNER, LEFT, RIGHT, FULL JOIN만 지원합니다.")
        target = join.this
        alias = target.alias_or_name.lower()
        right = _resolve(target.name, list(tables))
        if alias in aliases:
            raise ValueError("각 테이블에 다른 별칭을 지정하세요.")
        left, xs, ys = _join_keys(join, aliases)
        x = [_resolve(key, tables[left].columns) for key in xs]
        y = [_resolve(key, tables[right].columns) for key in ys]
        checks.append(check_join(tables, left, x, right, y, kind))
        aliases[alias] = right
    return aliases, checks


def _lineage(
    tables: dict[str, pl.DataFrame], tree: exp.Select, aliases: dict[str, str], output: list[str]
) -> dict[str, tuple[str, str]]:
    """Follow direct projections by position, including DuckDB's renamed duplicate columns."""
    origins: list[tuple[str, str] | None] = []
    using = {key.name.lower() for j in tree.args.get("joins", []) for key in j.args.get("using") or ()}
    for expr in tree.expressions:
        item = expr.unalias().unnest()
        if not isinstance(item, (exp.Column, exp.Star)):
            origins.append(None)
            continue
        qualifier = item.table.lower() if isinstance(item, exp.Column) else ""
        fields = [
            (table, col)
            for alias, table in aliases.items()
            if not qualifier or alias == qualifier
            for col in tables[table].columns
        ]
        if item.is_star:
            star = item.this if isinstance(item, exp.Column) else item
            if any(star.args.values()):
                return {}
            merged: set[str] = set()
            for table, col in fields:
                if not qualifier and col.lower() in using:
                    if col.lower() not in merged:
                        origins.append(None)
                        merged.add(col.lower())
                else:
                    origins.append((table, col))
        else:
            matches = [pair for pair in fields if pair[1].lower() == item.name.lower()]
            origins.append(matches[0] if len(matches) == 1 else None)
    if len(output) != len(origins):
        return {}
    return {name: src for name, src in zip(output, origins) if src is not None}


def _row_bound(tree: exp.Select, clause: str) -> int | None:
    node = tree.args.get(clause)
    if node is None:
        return None
    value = node.expression
    if not isinstance(value, exp.Literal) or not value.is_int or value.is_string:
        raise ValueError("LIMIT과 OFFSET은 음이 아닌 정수로 지정하세요.")
    return int(value.this)


def _execute(tables: dict[str, pl.DataFrame], sql: str, names: set[str]) -> pl.DataFrame:
    config: dict[str, str | bool | int | float | list[str]] = {
        "enable_external_access": False,
        "autoload_known_extensions": False,
        "autoinstall_known_extensions": False,
        "python_enable_replacements": False,
        "memory_limit": "512MB",
        "max_temp_directory_size": "0B",
        "threads": 2,
    }
    with duckdb.connect(":memory:", config=config) as conn:
        for name in names:
            conn.register(name, tables[name].to_arrow())
        timer = Timer(20, conn.interrupt)
        timer.start()
        try:
            cursor = conn.execute(f"SELECT * FROM ({sql}) AS result LIMIT {MAX_ROWS + 1}")
            reader = cursor.to_arrow_reader(1024)
            batches = []
            size = rows = 0
            for batch in reader:
                size += batch.nbytes
                rows += batch.num_rows
                if size > MAX_BYTES or rows > MAX_ROWS:
                    raise ValueError(
                        "결과가 10만 행 또는 64 MiB를 초과합니다. WHERE나 LIMIT를 사용하세요."
                    )
                batches.append(batch)
            return pl.DataFrame(pa.Table.from_batches(batches, schema=reader.schema))
        finally:
            timer.cancel()


def run_query(tables: dict[str, pl.DataFrame], sql: str) -> QueryResult:
    try:
        tree = _select(sql)
        limit = _row_bound(tree, "limit")
        offset = _row_bound(tree, "offset") or 0
        aliases, checks = _prepare(tables, tree)
        for check in checks:
            if check.type_conflict:
                raise ValueError(f"{check.left.label} ↔ {check.right.label} · {check.warnings[0]}")
        canonical = tree.sql(dialect="duckdb", identify=True, comments=False)
        frame = _execute(tables, canonical, set(aliases.values()))
        return QueryResult(frame, checks, _lineage(tables, tree, aliases, frame.columns), limit, offset)
    except RecursionError as exc:
        raise ValueError("SQL이 너무 복잡합니다. 조건을 줄여 주세요.") from exc
    except (
        duckdb.Error,
        sqlglot.errors.SqlglotError,
        pa.ArrowException,
        pl.exceptions.PolarsError,
    ) as exc:
        raise ValueError(f"쿼리를 처리할 수 없습니다. {exc}") from exc
