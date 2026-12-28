import json
import unicodedata
from collections import Counter
from itertools import combinations

import polars as pl
from rapidfuzz.fuzz import ratio

from autoeda.domain import CATEGORIES, NUMERIC, Analyzer
from autoeda.routing.literals import decode
from autoeda.statistics import describe


def frequency(series, top_n=None):
    values = series.drop_nulls()
    result = (
        values.cast(pl.String)
        .alias("value")
        .value_counts()
        .sort(["count", "value"], descending=[True, False])
    )
    if top_n and len(result) > top_n:
        group = "기타"
        while group in result["value"]:
            group += "*"
        result = result.head(top_n).vstack(
            pl.DataFrame(
                {"value": [group], "count": [result["count"][top_n:].sum()]}, schema=result.schema
            )
        )
    return result.with_columns(
        percent=pl.col("count") * 100.0 / max(1, len(values)),
        cumulative=pl.col("count").cum_sum() * 100.0 / max(1, len(values)),
    )


def canonical(value):
    return "".join(c for c in unicodedata.normalize("NFKC", value).casefold() if c.isalnum())


def suggestions(series: pl.Series):
    # Candidate generation is deliberately bounded. Only an explicit mapping can merge two values.
    values = frequency(series).head(160)["value"].to_list()
    keys = {s: canonical(s) for s in values}
    matches = []
    for a, b in combinations(values, 2):
        x, y = keys[a], keys[b]
        if not (x and y):
            continue
        similarity = ratio(x, y, score_cutoff=55)
        if similarity >= 80 or (min(len(x), len(y)) >= 2 and (x.startswith(y) or y.startswith(x))):
            matches.append({"대표 후보": a, "원본": b, "유사도": round(ratio(x, y), 1)})
    return sorted(matches, key=lambda r: -r["유사도"])[:50]


def unpack(series, kind):
    parts = []
    for i, value in enumerate(series, 1):
        obj = decode(value)
        if kind == "json" and isinstance(obj, dict):
            fields = {
                str(k): json.dumps(v, ensure_ascii=False)
                if isinstance(v, (list, dict))
                else str(v)
                if v is not None
                else None
                for k, v in obj.items()
            }
            if len(fields) > 512:
                raise ValueError("JSON 필드가 512개를 넘습니다.")
            parts.append({**{"field." + k: v for k, v in fields.items()}, "row_id": i})
        if kind == "list" and isinstance(obj, list):
            if len(parts) + len(obj) > 100000:
                raise ValueError("펼친 행이 10만 개를 넘습니다. 먼저 행을 제한하세요.")
            parts.extend(
                {"row_id": i, "element": str(v) if v is not None else None, "length": len(obj)}
                for v in obj
            )
        if len(parts) > 100000:
            raise ValueError("펼친 행이 10만 개를 넘습니다. 먼저 행을 제한하세요.")
    return pl.DataFrame(parts, infer_schema_length=None)


def period(series, unit):
    if unit == "hour":
        return series.dt.hour()
    return series.dt.truncate(unit)


def structured(series, config):
    kinds: Counter[str] = Counter()
    for value in series.drop_nulls().head(config.sample_size):
        kinds[type(decode(value)).__name__] += 1
    return {"sample": sum(kinds.values()), "types": dict(kinds)}


def categories(series, config):
    freq = frequency(series)
    return {
        "top": freq.head(config.top_n).to_dicts(),
        "rare_categories": int((freq["percent"] < config.rare_pct).sum()),
        "diversity": 1 - (freq["percent"] / 100).pow(2).sum() if len(freq) else None,
    }


def numbers(series, config):
    result = describe(series)
    # Converted nulls include invalid input. The pipeline reports original missing and invalid separately.
    del result["null_count"], result["null_ratio"]
    if series.drop_nulls().len() and series.n_unique() <= config.top_n:
        result["top"] = frequency(series).to_dicts()
    return result


def identifiers(series, config):
    present = series.drop_nulls()
    return {
        "duplicates": len(present) - present.n_unique(),
        "unique_share": present.n_unique() / max(len(present), 1),
    }


def text_length(series, config):
    size = series.str.len_chars()
    return {"mean_length": size.mean(), "max_length": size.max()}


def temporal(series, config):
    return {
        "min": series.min(),
        "max": series.max(),
        "distinct_dates": series.dt.date().drop_nulls().n_unique(),
    }


ANALYZERS: dict[str, Analyzer] = {
    **dict.fromkeys(NUMERIC, numbers),
    **dict.fromkeys(CATEGORIES, categories),
    **dict.fromkeys(["identifier", "image", "email", "url"], identifiers),
    **dict.fromkeys(["datetime", "time"], temporal),
    **dict.fromkeys(["json", "list", "mixed"], structured),
    "text": text_length,
}
