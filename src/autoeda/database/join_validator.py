"""Estimate join sizes exactly without materializing the expanded rows."""

from collections.abc import Sequence
from dataclasses import dataclass

import polars as pl

JOIN_TYPES = ("INNER", "LEFT", "RIGHT", "FULL")


@dataclass(frozen=True)
class KeyStats:
    table: str
    column: str | tuple[str, ...]
    dtype: str
    rows: int
    nulls: int
    distinct: int

    @property
    def duplicates(self) -> int:
        return self.rows - self.nulls - self.distinct

    @property
    def columns(self) -> tuple[str, ...]:
        return (self.column,) if isinstance(self.column, str) else self.column

    @property
    def label(self) -> str:
        name = self.column if isinstance(self.column, str) else f"({', '.join(self.column)})"
        return f"{self.table}.{name}"


@dataclass(frozen=True)
class JoinCheck:
    left: KeyStats
    right: KeyStats
    kind: str
    matched_left: int
    matched_right: int
    inner_rows: int
    many_to_many: bool
    type_conflict: bool

    @property
    def cardinality(self) -> str:
        return f"{'N' if self.left.duplicates else '1'}:{'N' if self.right.duplicates else '1'}"

    @property
    def output_rows(self) -> int:
        rows = self.inner_rows
        if self.kind in ("LEFT", "FULL"):
            rows += self.left.rows - self.matched_left
        if self.kind in ("RIGHT", "FULL"):
            rows += self.right.rows - self.matched_right
        return rows

    @property
    def integrity(self) -> float | None:
        valid = self.left.rows - self.left.nulls
        return None if self.type_conflict or not valid else self.matched_left / valid

    @property
    def warnings(self) -> list[str]:
        lhs, rhs = self.left, self.right
        if self.type_conflict:
            return [f"키 타입 충돌 · {lhs.dtype} / {rhs.dtype}. 두 열의 타입을 먼저 맞춰 주세요."]
        messages = []
        for key, matched in ((lhs, self.matched_left), (rhs, self.matched_right)):
            missing = key.rows - key.nulls - matched
            if missing:
                messages.append(f"{key.label} · 연결되지 않은 키 {missing:,}행")
            if key.nulls:
                messages.append(f"{key.label} · NULL 키 {key.nulls:,}행")
            if key.duplicates:
                messages.append(f"{key.label} · 중복 키 {key.duplicates:,}행 (첫 행 제외)")
            if self.inner_rows > matched:
                repeats = self.inner_rows - matched
                messages.append(
                    f"{key.table} · {repeats:,}행이 추가로 반복되어 합계가 달라질 수 있습니다."
                )
        if self.many_to_many:
            messages.append("다대다 연결 · 같은 값이 양쪽에서 반복됩니다.")
        if self.output_rows > lhs.rows:
            messages.append(f"행 증가 · 기준 테이블보다 {self.output_rows - lhs.rows:,}행 많습니다.")
        lost_l = lhs.rows - self.matched_left if self.kind in ("INNER", "RIGHT") else 0
        lost_r = rhs.rows - self.matched_right if self.kind in ("INNER", "LEFT") else 0
        if lost_l or lost_r:
            messages.append(f"{self.kind} JOIN에서 제외 · 왼쪽 {lost_l:,}행, 오른쪽 {lost_r:,}행")
        return messages


def _counts(
    frame: pl.DataFrame, table: str, columns: tuple[str, ...], name: str
) -> tuple[KeyStats, pl.DataFrame]:
    keys = pl.DataFrame([frame[col].alias(f"k{i}") for i, col in enumerate(columns)])
    valid = keys.drop_nulls()
    counts = valid.group_by(valid.columns).len(name=name).cast({name: pl.UInt64})
    stats = KeyStats(
        table,
        columns[0] if len(columns) == 1 else columns,
        ", ".join(map(str, keys.dtypes)),
        frame.height,
        frame.height - valid.height,
        counts.height,
    )
    return stats, counts


def check_join(
    tables: dict[str, pl.DataFrame],
    left: str,
    left_key: str | Sequence[str],
    right: str,
    right_key: str | Sequence[str],
    kind: str = "INNER",
) -> JoinCheck:
    if kind not in JOIN_TYPES:
        raise ValueError("지원하지 않는 JOIN 방식입니다.")
    a = (left_key,) if isinstance(left_key, str) else tuple(left_key)
    b = (right_key,) if isinstance(right_key, str) else tuple(right_key)
    if not a or len(a) != len(b) or len(set(a)) != len(a) or len(set(b)) != len(b):
        raise ValueError("양쪽 JOIN 키를 중복 없이 같은 개수로 선택하세요.")
    lk, lhs = _counts(tables[left], left, a, "a")
    rk, rhs = _counts(tables[right], right, b, "b")
    keys = lhs.columns[:-1]
    for key in keys:
        x_type, y_type = lhs.schema[key], rhs.schema[key]
        if x_type == y_type or pl.Null in (x_type, y_type):
            continue
        if x_type.is_integer() and y_type.is_integer():
            lhs, rhs = lhs.cast({key: pl.Int128}), rhs.cast({key: pl.Int128})
        elif x_type.is_float() and y_type.is_float():
            lhs, rhs = lhs.cast({key: pl.Float64}), rhs.cast({key: pl.Float64})
        else:
            return JoinCheck(lk, rk, kind, 0, 0, 0, False, True)
    if lhs.is_empty() or rhs.is_empty():
        return JoinCheck(lk, rk, kind, 0, 0, 0, False, False)
    x, y = pl.col("a"), pl.col("b")
    matches = lhs.join(rhs, on=keys, how="inner")
    ml, mr, size, many = matches.select(
        x.sum(), y.sum(), (x * y).sum().alias("size"), ((x > 1) & (y > 1)).any().alias("many")
    ).row(0)
    return JoinCheck(lk, rk, kind, ml, mr, size, many, False)
