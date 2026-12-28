"""Rank a bounded set of compatible pairs before computing full-data summaries."""

from itertools import combinations

import numpy as np
import polars as pl

from autoeda.domain import CATEGORIES as CATEGORY
from autoeda.domain import NUMERIC
from autoeda.temporal import is_year

TEMPORAL = {"datetime", "time", "year"}
KINDS = {
    "지리 분포": ("latitude", "longitude"),
    "산점도와 회귀": ("number", "number"),
    "집단별 분포": ("category", "number"),
    "교차표": ("category", "category"),
    "시계열 집계": ("date", "number"),
    "시기별 빈도": ("date", "category"),
    "단어별 평균": ("text", "number"),
    "그룹별 키워드": ("text", "category"),
}


def pair_types(data: pl.DataFrame, types: dict[str, str]) -> dict[str, str]:
    return {c: "year" if t in NUMERIC | CATEGORY and is_year(data[c]) else t for c, t in types.items()}


def route(x: str, y: str) -> tuple[str, bool] | None:
    def kind(t: str) -> str:
        if t in NUMERIC:
            return "number"
        if t in CATEGORY:
            return "category"
        return "date" if t in TEMPORAL else t

    pair = (x, y) if {x, y} == {"latitude", "longitude"} else (kind(x), kind(y))
    for label, types in KINDS.items():
        if pair == types or pair[::-1] == types:
            return label, pair != types
    return None


def recommend(data: pl.DataFrame, types: dict[str, str]) -> list[tuple[str, str, str, float]]:
    if data.height < 2:
        return []
    types = pair_types(data, types)
    names = [c for c, t in types.items() if t in NUMERIC | CATEGORY | TEMPORAL | {"text"}]
    names.sort(key=lambda c: data[c].null_count())
    sample = (
        data.select(names[:24]).sample(n=min(data.height, 2000), seed=42) if names else pl.DataFrame()
    )
    unique = {s.name: s.drop_nulls().n_unique() for s in sample}
    candidates = [c for c in sample.columns if unique[c] > 1]
    ranked = []
    for x, y in combinations(candidates, 2):
        match = route(types[x], types[y])
        if not match:
            continue
        label, swap = match
        pair = sample.select(x, y).drop_nulls()
        if pair.height < 2:
            continue
        score = 0.60 * pair.height / sample.height + 0.1 * (pair.height >= 5)
        if types[x] in NUMERIC and types[y] in NUMERIC:
            a, b = pair[x].to_numpy(), pair[y].to_numpy()
            if np.ptp(a) and np.ptp(b):
                score += 0.3 * abs(float(np.corrcoef(a, b)[0, 1]))
        else:
            score += 0.15 if "text" in (types[x], types[y]) else 0.20
        for c in (x, y):
            if types[c] in CATEGORY and unique[c] > 20:
                score *= 0.7
        ranked.append((y if swap else x, x if swap else y, label, float(score)))
    return sorted(ranked, key=lambda item: -item[3])[:10]


def prepare(
    data: pl.DataFrame, x: str, y: str, kind: str, *, warnings: list[str] | None = None
) -> pl.DataFrame:
    """Rows carry one-based source IDs even after token expansion."""
    xs, ys = KINDS[kind]
    pair = (
        data.select(pl.col(x).alias("x"), pl.col(y).alias("y"))
        .with_row_index("row", offset=1)
        .drop_nulls()
    )
    for c, t in (("x", xs), ("y", ys)):
        if t in {"number", "latitude", "longitude"}:
            pair = pair.filter(pl.col(c).is_finite())
    for c, t in (("x", xs), ("y", ys)):
        if t == "category":
            s = pair[c].cast(pl.String)
            if s.n_unique() > 20:
                counts = s.value_counts().sort(["count", c], descending=[True, False])
                other = "기타 (합산)"
                while other in s:
                    other += "+"
                s = s.set(~s.is_in(counts[c].head(20).implode()), other)
                if warnings is not None:
                    warning = f"{c.upper()} 열의 {len(counts):,}개 범주 중 빈도 상위 20개를 제외한 나머지는 ‘{other}’로 묶었습니다."
                    if counts["count"][19] == counts["count"][20]:
                        warning += " 20위 동률은 범주명 오름차순으로 정했습니다."
                    warnings.append(warning)
            pair = pair.with_columns(s)
    if xs == "text":
        tokens = pl.col("x").str.extract_all(r"[가-힣A-Za-z0-9]+").list.unique(maintain_order=True)
        pair = pair.with_columns(tokens).explode("x", empty_as_null=True).drop_nulls()
        terms = pair.group_by("x").len().sort(["len", "x"], descending=[True, False]).head(20)
        pair = pair.join(terms.select("x"), on="x", how="semi")
    if xs == "latitude":
        pair = pair.filter(pl.col("x").is_between(-90, 90), pl.col("y").is_between(-180, 180))
    return pair


def selected_rows(pair: pl.DataFrame, values: list[list[str]], by_category: bool) -> pl.Series:
    """Match each selected group exactly, including multiple points on the same original row."""
    keys = ["x", "y"] if by_category else ["x"]
    selected = pl.DataFrame(values, schema={k: pair.schema[k] for k in keys}, orient="row")
    return pair.join(selected, on=keys, how="semi")["row"].unique().sort()
