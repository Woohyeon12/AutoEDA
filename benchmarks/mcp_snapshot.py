"""Measure existing immutable MCP tables; output aggregates only."""

import json
from time import perf_counter

from autoeda.loaders.mcp import locate, opened, read_documents, snapshot
from autoeda.services.pipeline import run
from autoeda.settings import configure


def main():
    root, checks = locate()
    config = configure()
    start = perf_counter()
    sources, meta = snapshot(root, checks)
    tables = run(sources, config)
    print(
        json.dumps(
            dict(
                summary_seconds=round(perf_counter() - start, 3),
                counts=meta["counts"],
                verified_year_units=meta["finance"]["verified_year_units"],
                comparable_sales=tables["finance"].clean["sales_million"].count(),
                cross_domain_sales=tables["company_year"].clean["sales_million"].count(),
            ),
            ensure_ascii=False,
        )
    )
    with opened(root) as db:
        for kind, identifier in [("news", "uid"), ("patents", "number"), ("papers", "cn")]:
            expected = db.execute(f"SELECT count(DISTINCT {identifier}) FROM {kind}").fetchone()[0]
            start = perf_counter()
            doc = read_documents(root, kind, full_text=True)
            loaded = perf_counter()
            result = run({kind: doc}, config)[kind]
            elapsed = perf_counter() - start
            assert expected == result.raw.height == result.clean.to_series(0).n_unique()
            print(
                json.dumps(
                    dict(
                        kind=kind,
                        rows=expected,
                        columns=result.raw.width,
                        seconds=round(elapsed, 3),
                        read_seconds=round(loaded - start, 3),
                        missing={k: p.missing for k, p in result.profiles.items()},
                        score=result.quality["score"],
                        duplicates=result.quality["duplicates"],
                    )
                )
            )
            del doc, result


if __name__ == "__main__":
    main()
