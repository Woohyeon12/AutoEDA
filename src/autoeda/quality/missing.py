"""Distinguish absent CSV fields from quoted blanks and explicit placeholders."""

import json

import polars as pl

from ..routing.literals import decode

KINDS = ("null", "empty", "whitespace", "placeholder", "empty_list")


def _empty_list(value: str) -> bool:
    items = decode(value)
    if not isinstance(items, list):
        return False
    while items:
        item = items.pop()
        if isinstance(item, list):
            items.extend(item)
        elif item is not None and (not isinstance(item, str) or item.strip()):
            return False
    return True


def strings(source: pl.Series) -> pl.Series:
    if source.dtype.is_nested() or source.dtype == pl.Object:
        return pl.Series(
            source.name,
            (
                None if v is None else json.dumps(v, ensure_ascii=False, default=str)
                for v in source.to_list()
            ),
            dtype=pl.String,
        )
    if source.dtype == pl.Binary:
        return source.bin.encode("base64")
    return source.cast(pl.String)


def missing_codes(values: pl.Series, *, literal: bool = False) -> pl.Series:
    # 0 = present. Positive codes correspond to KINDS in order.
    stripped = values.str.strip_chars()
    # Parse only distinct candidates whose first element could be blank.
    candidates = stripped.filter(stripped.str.contains(r"""^\[\s*(?:\]|\[|null|None|['"]['"\s\\])"""))
    blanks = [] if literal else [s for s in candidates.unique() if _empty_list(s)]
    return (
        values.to_frame()
        .select(
            pl.when(values.is_null())
            .then(1)
            .when(values == "")
            .then(2)
            .when(stripped == "")
            .then(3)
            .when(False if literal else stripped.str.contains(r"(?i)^(?:#?n/?a|<na>|none|null|nan|-)$"))
            .then(4)
            .when(stripped.is_in(blanks) if blanks else False)
            .then(5)
            .otherwise(0)
            .cast(pl.UInt8)
            .alias(values.name)
        )
        .to_series()
    )


def missing_mask(raw: pl.DataFrame, *, literal_columns: frozenset[str] = frozenset()) -> pl.DataFrame:
    return pl.DataFrame([missing_codes(strings(s), literal=s.name in literal_columns) > 0 for s in raw])
