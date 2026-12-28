"""Infer conservative JOIN candidates and audit non-null references to unique parents."""

import re
from dataclasses import dataclass
from itertools import combinations

import polars as pl
from rapidfuzz.fuzz import ratio

from .join_validator import JoinCheck, KeyStats, check_join

_SCOPED = {"id", "key", "code", "no", "number", "uuid", "guid", "번호", "코드", "아이디", "식별자"}
_PERIODS = {
    "year",
    "quarter",
    "month",
    "day",
    "date",
    "period",
    "fiscalyear",
    "yearmonth",
    "연도",
    "년도",
    "분기",
    "월",
    "연월",
    "일자",
    "날짜",
    "기간",
    "기준연도",
    "기준일",
}


def _unique(key: KeyStats) -> bool:
    return bool(key.rows and key.distinct == key.rows)


@dataclass(frozen=True)
class Relationship:
    check: JoinCheck
    similarity: float
    score: float

    @property
    def automatic(self) -> bool:
        c = self.check
        return bool(c.matched_left and not c.type_conflict and (_unique(c.left) or _unique(c.right)))


@dataclass(frozen=True)
class IntegrityStats:
    checks: tuple[JoinCheck, ...]

    @property
    def valid(self) -> int:
        return sum(c.left.rows - c.left.nulls for c in self.checks)

    @property
    def matched(self) -> int:
        return sum(c.matched_left for c in self.checks)

    @property
    def missing(self) -> int:
        return self.valid - self.matched

    @property
    def ratio(self) -> float | None:
        return self.matched / self.valid if self.valid else None


def _normalize(name: str) -> str:
    return re.sub(r"[\s_-]", "", name.casefold())


def _keys(table: str, frame: pl.DataFrame) -> dict[str, str]:
    result: dict[str, str] = {}
    ambiguous: set[str] = set()
    for col, dtype in frame.schema.items():
        if (
            dtype.is_nested()
            or dtype in (pl.Object, pl.Binary, pl.Boolean)
            or (dtype.is_numeric() and not dtype.is_integer())
        ):
            continue
        normalized = _normalize(col)
        if normalized in _SCOPED:
            scope = re.sub(r"ies$", "y", _normalize(table)).removesuffix("s")
            normalized = scope + normalized
        elif normalized not in _PERIODS:
            words = re.sub(r"(?<=[a-z0-9])(?=[A-Z])", "_", col).casefold()
            last = re.split(r"[\W_]+", words)[-1]
            if last not in _SCOPED | {"sku", "isbn", "barcode"} and not re.search(
                r"(?:번호|코드|아이디|식별자|[가-힣]id)$", words
            ):
                continue
        if normalized in result:
            ambiguous.add(normalized)
        result[normalized] = col
    return {name: col for name, col in result.items() if name not in ambiguous}


def _rank(check: JoinCheck, similarity: float) -> Relationship:
    lhs, rhs = check.left, check.right
    unique = rhs.distinct / max(rhs.rows, 1)
    coverage = check.matched_left / max(lhs.rows, 1)
    multiplier = check.inner_rows / max(check.matched_left, 1)
    score = (0.25 * similarity + 0.3 * unique + 0.45 * coverage) / max(1, multiplier)
    return Relationship(check, similarity, 0 if check.type_conflict else score)


def infer_relationships(tables: dict[str, pl.DataFrame]) -> list[Relationship]:
    """Match identifiers on both sides and keep shared periods in the same key."""
    names = {table: _keys(table, frame) for table, frame in tables.items()}
    ranked = []
    for t, u in combinations(sorted(names), 2):
        left, right = names[t], names[u]
        shared = left.keys() & right.keys()
        identifiers = sorted(shared - _PERIODS)
        periods = sorted(shared & _PERIODS)
        if not identifiers:
            continue
        keys = identifiers + periods
        xs = [left[k] for k in keys]
        ys = [right[k] for k in keys]
        sim = sum(ratio(_normalize(x), _normalize(y)) for x, y in zip(xs, ys)) / (100 * len(keys))
        c = check_join(tables, t, xs, u, ys)
        reverse = JoinCheck(
            c.right,
            c.left,
            c.kind,
            c.matched_right,
            c.matched_left,
            c.inner_rows,
            c.many_to_many,
            c.type_conflict,
        )
        ranked.append(
            max(
                (_rank(c, sim), _rank(reverse, sim)),
                key=lambda rel: (_unique(rel.check.right), rel.score),
            )
        )
    return sorted(ranked, key=lambda rel: (rel.automatic, rel.score), reverse=True)


def integrity_stats(
    tables: dict[str, pl.DataFrame], table: str, relationships: list[Relationship] | None = None
) -> IntegrityStats:
    """Audit each inferred reference once. A yearly subset is not an unqualified parent."""
    if relationships is None:
        relationships = infer_relationships(tables)
    candidates = []
    for rel in relationships:
        c = rel.check
        lhs, rhs = c.left, c.right
        if lhs.table != table or not lhs.duplicates or not _unique(rhs) or c.type_conflict:
            continue
        if any(
            _normalize(col) in _PERIODS and col not in rhs.columns for col in tables[rhs.table].columns
        ):
            continue
        candidates.append(c)
    # Prefer a complete identifier directory over a narrower compound or partial match.
    candidates.sort(key=lambda c: (len(c.left.columns), -c.matched_left, -c.right.rows, c.right.table))
    checks: list[JoinCheck] = []
    for check in candidates:
        if not any(set(c.left.columns).issubset(check.left.columns) for c in checks):
            checks.append(check)
    return IntegrityStats(tuple(checks))


def integrity_ratio(
    tables: dict[str, pl.DataFrame], table: str, relationships: list[Relationship] | None = None
) -> float | None:
    return integrity_stats(tables, table, relationships).ratio
