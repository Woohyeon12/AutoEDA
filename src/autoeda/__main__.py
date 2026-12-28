"""Reproducible batch entry point. No input is modified."""

import argparse
import json
from datetime import datetime
from pathlib import Path

from autoeda.loaders import check_size, read_csv
from autoeda.loaders.mcp import locate, read_documents, snapshot
from autoeda.reporting import export
from autoeda.services.pipeline import run
from autoeda.settings import configure, home


def main():
    parser = argparse.ArgumentParser(description="AutoEDA 로컬 배치 분석")
    parser.add_argument("csv", type=Path, nargs="*", help="비우면 MCP 로컬 사본 사용")
    parser.add_argument("--output", type=Path, help="새로 만들 폴더")
    parser.add_argument(
        "--documents", action="store_true", help="MCP 문서 3종의 전체 원문 프로필도 계산"
    )
    parser.add_argument(
        "--formats",
        choices=["pdf", "json", "csv", "html"],
        nargs="+",
        default=["pdf", "json", "csv", "html"],
    )
    args = parser.parse_args()
    config = configure()
    if args.csv and args.documents:
        parser.error("CSV와 MCP 문서 분석은 별도로 실행하세요.")
    root, checks = locate()
    meta: dict = {}
    if args.csv:
        check_size(sum(p.stat().st_size for p in args.csv), config)
        if len({p.stem.casefold() for p in args.csv}) != len(args.csv):
            parser.error("파일명이 중복됩니다.")
        sources = {p.stem: read_csv(p.read_bytes(), config) for p in args.csv}
    else:
        sources, meta = snapshot(root, checks)
    out = args.output or home() / "outputs" / datetime.now().strftime("%Y%m%d-%H%M%S")
    out.mkdir(parents=True, exist_ok=False)
    print(out, flush=True)
    if meta:
        if "pdf" in args.formats:
            from autoeda.reporting.corpus import corpus_pdf

            (out / "AutoEDA-MCP.pdf").write_bytes(corpus_pdf(sources, meta))
        if "csv" in args.formats:
            for key in ["annual", "monthly"]:
                sources[key].frame.write_csv(out / f"{key}-counts.csv", include_bom=True)
        if "json" in args.formats:
            (out / "coverage.json").write_text(
                json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf8"
            )

    def save(items):
        for name, table in run(items, config).items():
            print(name, table.raw.shape, "score", table.quality["score"], flush=True)
            for fmt in args.formats:
                (out / f"{name}.{fmt}").write_bytes(export(fmt, name, table, config, meta))

    save(sources)
    if args.documents:
        for key in ("news", "patents", "papers"):
            save({key: read_documents(root, key, full_text=True)})


if __name__ == "__main__":
    main()
