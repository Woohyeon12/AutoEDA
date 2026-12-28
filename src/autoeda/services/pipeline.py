import logging
from dataclasses import dataclass, field, replace
from typing import Any

import polars as pl

from autoeda.analyzers.values import ANALYZERS
from autoeda.database.relationship import infer_relationships, integrity_stats
from autoeda.domain import CATEGORIES, NUMERIC, AnalysisResult
from autoeda.loaders import Source
from autoeda.profiling import ColumnProfile, profile
from autoeda.quality import assess
from autoeda.routing import train_model
from autoeda.settings import Settings
from autoeda.temporal import is_year, precision
from autoeda.visualization.recommender import recommend


@dataclass
class Table:
    source: Source
    clean: pl.DataFrame
    profiles: dict[str, ColumnProfile]
    results: dict[str, AnalysisResult] = field(default_factory=dict)
    quality: dict = field(default_factory=dict)
    overrides: dict[str, str] = field(default_factory=dict)

    @property
    def types(self):
        return {k: p.semantic for k, p in self.profiles.items()}

    @property
    def raw(self):
        return self.source.frame

    @property
    def missing_rate(self):
        return sum(p.missing for p in self.profiles.values()) / max(1, self.raw.height * self.raw.width)

    @property
    def outliers(self):
        return sum(r.metrics.get("outliers", 0) for r in self.results.values())

    @property
    def outlier_rows(self):
        flags = [
            ~pl.col(k).cast(pl.Float64).is_between(m["lower"], m["upper"])
            for k, result in self.results.items()
            if (m := result.metrics).get("outliers")
        ]
        return self.clean.select(pl.any_horizontal(flags).sum()).item() if flags else 0


def analyze(source: Source, config: Settings, *, overrides=None, model=None, registry=None) -> Table:
    clean, profiles = profile(
        source.frame,
        overrides=(source.contract or {}) | (overrides or {}),
        model=model,
        image_root=source.folder,
        literal_columns=source.literal_columns,
        sample_size=config.sample_size,
        thresholds=config.thresholds,
    )
    table = Table(source, clean, profiles, overrides=overrides or {})
    for col, p in profiles.items():
        if source.contract and source.contract.get(col) == p.semantic and col not in table.overrides:
            profiles[col] = replace(p, reason=f"{source.origin}의 열 정의에서 가져온 유형입니다.")
        fn = (registry if registry is not None else ANALYZERS).get(p.semantic)
        metrics: dict[str, Any] = dict(
            total=len(clean),
            count=len(clean) - clean[col].null_count(),
            missing=p.missing,
            unique=p.unique,
            invalid=p.invalid,
        )
        warnings = []
        if p.invalid:
            warnings.append(f"형식·범위 오류 후보 {p.invalid:,}개")
        if p.confidence < config.thresholds[0]:
            warnings.append("의미 유형을 검토하세요.")
        try:
            if fn:
                extra = fn(clean[col], config)
                metrics = {**extra, **metrics}
            if p.semantic in NUMERIC | CATEGORIES and is_year(clean[col]):
                metrics["precision"] = "year"
                for key in ("outliers", "extreme_outliers"):
                    metrics.pop(key, None)
            elif p.semantic == "datetime":
                metrics["precision"] = precision(source.frame[col], clean[col])
            elif p.semantic == "time":
                metrics["precision"] = "time"
                metrics.pop("distinct_dates", None)
                for key in ("min", "max"):
                    if metrics.get(key) is not None:
                        metrics[key] = str(metrics[key].time())
            elif metrics.get("outliers") and metrics.get("iqr") == 0:
                warnings.append("사분위 범위가 0이어서 중심값과 다른 값이 모두 후보입니다.")
            charts = recommend(p.semantic, metrics, config)
        except (ValueError, ArithmeticError, TypeError, pl.exceptions.PolarsError) as exc:
            logging.warning("Analyzer %s: %s", p.semantic, type(exc).__name__)
            warnings.append("상세 분석을 적용할 수 없어 기본 프로필만 제공합니다.")
            charts = ()
        table.results[col] = AnalysisResult(col, p.semantic, metrics, charts, tuple(warnings))
    return table


def audit(tables: dict[str, Table], config: Settings, history=None):
    frames = {k: v.clean for k, v in tables.items()}
    relationships = infer_relationships(frames)
    for name, table in tables.items():
        integrity = integrity_stats(frames, name, relationships)
        table.quality = assess(
            table.raw,
            table.clean,
            table.profiles,
            integrity=None if integrity.ratio is None else integrity.ratio * 100,
            integrity_violations=integrity.missing,
            weights=config.weights,
            baseline=history.previous(name) if history else None,
        )
        if integrity.checks:
            refs = [f"{c.left.label} → {c.right.label}" for c in integrity.checks]
            table.quality["formulas"]["integrity"] = (
                f"추정 참조키 {integrity.valid:,}건 중 {integrity.matched:,}건 일치 · " + ", ".join(refs)
            )
        if history:
            history.save(
                name,
                table.source.digest,
                table.raw.height,
                table.quality["score"],
                table.types,
                config.model_dump_json(),
            )


def run(sources: dict[str, Source], config: Settings, *, history=None, overrides=None):
    feedback = history.feedback() if history else []
    model = train_model(feedback) if feedback else None
    tables = {
        k: analyze(v, config, model=model, overrides=(overrides or {}).get(k))
        for k, v in sources.items()
    }
    audit(tables, config, history)
    return tables
