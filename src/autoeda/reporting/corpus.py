"""Two-page Korean report on aggregate MCP coverage only."""

import os
from io import BytesIO
from pathlib import Path

import polars as pl
from reportlab.lib.colors import HexColor
from reportlab.lib.pagesizes import A4
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen.canvas import Canvas

from autoeda.loaders import Source

GREEN, ORANGE, BLUE = "#116B5A", "#E48152", "#547FA1"
INK, MUTED, LINE, PALE = "#162C32", "#486367", "#DAE6E2", "#EFF6F3"


def corpus_pdf(sources: dict[str, Source], meta: dict) -> bytes:
    fonts = Path(os.environ.get("WINDIR", "C:/Windows")) / "Fonts"
    for name, file in [("Corpus", "malgun.ttf"), ("CorpusBold", "malgunbd.ttf")]:
        if not (fonts / file).is_file():
            raise ValueError("이 보고서에는 맑은 고딕 글꼴이 필요합니다.")
        if name not in pdfmetrics.getRegisteredFontNames():
            pdfmetrics.registerFont(TTFont(name, str(fonts / file)))
    buffer = BytesIO()
    page = Canvas(buffer, pagesize=A4)
    page.setTitle("KTL MCP 데이터 수록 범위와 검증 결과")
    page.setAuthor("AutoEDA")
    width, height = A4
    right = width - 40

    def text(
        x: float,
        y: float,
        value: str,
        size: float = 10,
        color: str = INK,
        bold: bool = False,
        align_right: bool = False,
    ) -> None:
        page.setFillColor(HexColor(color))
        page.setFont("CorpusBold" if bold else "Corpus", size)
        draw = page.drawRightString if align_right else page.drawString
        draw(x, height - y, value)

    def bar(x: float, y: float, w: float, h: float, color: str) -> None:
        page.setFillColor(HexColor(color))
        page.rect(x, height - y - h, w, h, fill=1, stroke=0)

    def header(number: int, title: str, subtitle: str) -> None:
        bar(40, 36, 12, 12, GREEN)
        bar(54, 41, 7, 7, ORANGE)
        text(69, 47, "AutoEDA    /    KTL MCP", 10, GREEN, True)
        text(right, 47, "데이터 수록 현황" if number == 1 else "기업 자료 검증", 10, MUTED, False, True)
        bar(40, 62, right - 40, 1, LINE)
        text(40, 108, title, 25, INK, True)
        text(40, 136, subtitle, 10.5, MUTED)
        bar(40, 786, right - 40, 1, LINE)
        text(40, 806, "자료  ·  KTL MCP 로컬 사본    /    집계값 기준", 8.5, MUTED)
        text(right, 806, f"0{number}    /    02", 9, GREEN, True, True)

    def note(y: float, title: str, message: str) -> None:
        text(40, y, title, 11, INK, True)
        text(40, y + 20, message, 9.7, MUTED)

    annual = sources["annual"].frame.sort("year")
    labels = ["뉴스", "특허", "논문"]
    colors = [GREEN, ORANGE, BLUE]
    keys = ["news_count", "patent_count", "paper_count"]
    totals = [int(annual[k].sum()) for k in keys]
    common = annual.drop_nulls(keys).tail(6)
    header(
        1,
        "문서 수록 범위와 연도별 분포",
        f"뉴스·특허·논문 총 {sum(totals):,}건을 각 자료의 수록 행 기준으로 집계했습니다.",
    )
    for i, (label, color, total, key) in enumerate(zip(labels, colors, totals, keys)):
        x = 40 + 177 * i
        bar(x, 166, 159, 3, color)
        text(x, 192, label, 11, INK, True)
        text(x, 225, f"{total:,}건", 21, INK, True)
        period = annual.filter(pl.col(key) > 0)["year"]
        time_range = f"{period[0]} ~ {period[-1]}년 수록" if len(period) else "수록 기간 없음"
        text(x, 245, time_range, 9.5, MUTED)
    text(40, 293, "세 자료가 모두 있는 최근 연도", 15, INK, True)
    text(right, 293, "단위  건", 9, MUTED, False, True)
    if len(common):
        peak = max(max(common[k].to_list()) for k in keys)
        for i, (label, color, key) in enumerate(zip(labels, colors, keys)):
            x = 106 + 151 * i
            bar(x, 313, 8, 8, color)
            text(x + 14, 321, label, 10, INK, True)
            for j, (year, n) in enumerate(common.select("year", key).iter_rows()):
                y = 346 + j * 37
                if not i:
                    text(40, y + 9, str(year), 10, INK, True)
                bar(x, y, 81, 10, PALE)
                bar(x, y, 81 * n / max(1, peak), 10, color)
                text(x + 140, y + 9, f"{n:,}", 9.5, INK, False, True)
        top = common.sort("patent_count", descending=True).row(0, named=True)
        text(
            40,
            580,
            f"표시한 연도 중 특허 문서는 {top['year']}년에 {top['patent_count']:,}건으로 가장 많았습니다.",
            10,
            GREEN,
            True,
        )
    else:
        text(40, 350, "세 자료에 공통으로 수록된 연도가 없습니다.", 11, MUTED)
    bar(40, 601, right - 40, 1, LINE)
    ranges = meta["ranges"]
    note(
        631,
        "자료마다 마지막 수록 시점이 다릅니다.",
        f"뉴스는 {ranges['news'][-1]}, 특허는 {ranges['patents'][-1]}까지입니다. 논문은 연도만 집계합니다.",
    )
    note(
        687,
        "수록 건수만으로 연구 활동의 증감을 판단하기 어렵습니다.",
        "수집 기간과 자료원, 공개 시점이 다릅니다. 기록이 없는 기간은 0건으로 채우지 않았습니다.",
    )
    note(
        743,
        "기업별 출원 집계에는 공동 출원이 반영됩니다.",
        "같은 특허를 여러 기업이 출원하면 각 기업에 한 번씩 집계하므로 전체 고유 특허 수와 달라집니다.",
    )
    page.showPage()

    registry = sources["companies"].frame.select("stock_code").unique()
    linked = sources["company_year"].frame
    finance = meta["finance"]
    header(
        2,
        "기업 자료의 연결 범위와 재무 단위",
        f"명부 {len(registry):,}종목을 기준으로 자료별 연결 종목 수와 재무 금액의 사용 범위를 확인했습니다.",
    )
    text(40, 182, "자료별 연결 종목", 15, INK, True)
    text(right, 182, "명부 대비 비율", 9, MUTED, False, True)
    for i, (name, frame) in enumerate(
        [
            ("특허 출원", linked.filter(pl.col("filing_count") > 0)),
            ("뉴스", linked.filter(pl.col("news_count") > 0)),
            ("논문", linked.filter(pl.col("paper_count") > 0)),
            ("재무", sources["finance"].frame),
            ("기술·인력", sources["tech"].frame),
        ]
    ):
        n = registry.join(frame, on="stock_code", how="semi").height
        share = n / max(1, len(registry))
        y = 207 + i * 32
        text(40, y + 10, name, 10, INK, True)
        bar(127, y, 280, 11, PALE)
        bar(127, y, 280 * share, 11, GREEN if i < 3 else BLUE)
        text(483, y + 10, f"{n:,}종목", 10, INK, False, True)
        text(right, y + 10, f"{share:.1%}", 10, GREEN, True, True)
    text(
        40,
        373,
        "한 종목을 자료별로 한 번씩 집계합니다. 뉴스 제목과 논문 소속 정보의 연결은 일부 문서에 한정됩니다.",
        9,
        MUTED,
    )
    total = finance["rows"]
    verified = finance["verified_rows"]
    text(40, 426, "재무 금액 단위 확인", 15, INK, True)
    text(
        40,
        453,
        f"원본 {finance['source_rows']:,}행 중 기준 연도와 기업 정보를 확인한 {total:,}행을 분석했습니다.",
        10,
        MUTED,
    )
    offset = 40.0
    for i, (label, color, value) in enumerate(
        [
            ("통과 그룹 소속", GREEN, verified),
            ("단위 누락", ORANGE, finance["missing_unit"]),
            ("단위 미검증", BLUE, finance["unverified_unit"]),
        ]
    ):
        span = value / max(total, 1) * (right - 40)
        bar(offset, 473, span, 15, color)
        offset += span
        x = 40 + i * 176
        bar(x, 505, 8, 8, color)
        text(x + 14, 513, f"{label}  {value:,}행", 9.5, INK, True)
    bar(40, 538, right - 40, 80, PALE)
    text(54, 565, f"통과 그룹 소속 행 비율  {verified / max(1, total):.1%}", 13, GREEN, True)
    text(
        54,
        586,
        f"비교 기준과 연결한 표본 {finance['checks_matched']:,}개 중 연도·단위별 매출액 대조를 통과한 조합은 {finance['verified_groups']:,}개입니다.",
        9.5,
    )
    text(
        54,
        603,
        f"표본 확인 결과를 같은 연도·단위에 적용합니다. 개별 대조에서 불일치한 {finance['mismatches']:,}개 항목은 제외했습니다.",
        9.5,
    )
    note(
        651,
        "금액 비교에는 사용 가능한 항목만 포함합니다.",
        f"백만원 기준 매출액 {finance['coverage']['sales_million']:,}행, 영업이익 {finance['coverage']['op_profit_million']:,}행입니다. 연구개발비는 별도 단위 기준을 따릅니다.",
    )
    counts = meta["counts"]
    note(
        715,
        f"기업별 출원 기록 {counts['filings']:,}건 중 고유 특허는 {counts['unique_filings']:,}건입니다.",
        f"기업별 출원 자료의 수록 기간은 {ranges['filings'][0]}~{ranges['filings'][-1]}년입니다. 특허 문서 전체와 대상 및 기간이 다릅니다.",
    )
    page.showPage()
    page.save()
    return buffer.getvalue()
