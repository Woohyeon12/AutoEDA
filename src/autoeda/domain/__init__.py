from dataclasses import dataclass
from typing import Protocol

import polars as pl

from autoeda.settings import Settings

NUMERIC = {"continuous", "discrete", "currency", "percent", "latitude", "longitude"}
CATEGORIES = {"categorical", "ordinal", "normalized", "boolean"}


class Analyzer(Protocol):
    def __call__(self, series: pl.Series, config: Settings, /) -> dict: ...


@dataclass(frozen=True)
class AnalysisResult:
    column: str
    semantic_type: str
    metrics: dict
    charts: tuple[dict, ...]
    warnings: tuple[str, ...] = ()
