from io import BytesIO

import polars as pl
from pypdf import PdfReader

from autoeda.loaders import derived
from autoeda.reporting.pdf import pdf
from autoeda.services.demo import examples
from autoeda.services.pipeline import analyze, run
from autoeda.settings import configure


def test_demo_pdf_aggregates_and_no_raw_records() -> None:
    cfg = configure()
    table = run(examples(cfg), cfg)["orders"]
    data = pdf("orders", table, cfg)
    doc = PdfReader(BytesIO(data))
    assert len(doc.pages) == 2
    page, details = (p.extract_text() for p in doc.pages)
    assert f"{table.quality['score']:.1f}" in page and f"{table.raw.height:,}" in page
    assert "수치 분포" in page and "계산 근거" in page
    assert "표준편차" in details and "유형 판정 근거" in details
    assert all(name in details for name in table.raw.columns)
    assert table.raw["order_id"][0] not in page + details
    assert table.raw["상품"][0] not in page + details


def test_pdf_multi_page_long_columns_and_unavailable_score() -> None:
    cfg = configure()
    frame = pl.DataFrame({f"measure_{i:03}": [0, 2 * i, 3 * i] for i in range(66)})
    table = analyze(derived(frame, "test"), cfg)
    doc = PdfReader(BytesIO(pdf("sample" * 90, table, cfg)))
    assert len(doc.pages) > 4
    pages = [p.extract_text() for p in doc.pages]
    assert all("열 이름" in text for text in pages[1:])
    detail_rows = [line for page in pages[1:] for line in page.splitlines() if line[:1].isdigit()]
    assert all(sum(name in row for row in detail_rows) == 2 for name in frame.columns)
    empty = analyze(derived(pl.DataFrame(schema={"설명" * 100: pl.String}), "test"), cfg)
    fallback = PdfReader(BytesIO(pdf("empty", empty, cfg))).pages[0].extract_text()
    assert "해당 없음" in fallback and "의미 유형별 열 수" in fallback
