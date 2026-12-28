"""Local, deterministic vector reports. Only schema and aggregate results are printed."""

import math
import os
from collections import Counter
from functools import cache
from io import BytesIO
from pathlib import Path

import numpy as np
from reportlab.lib.pagesizes import A4
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.cidfonts import UnicodeCIDFont
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen.canvas import Canvas

from autoeda.domain import NUMERIC
from autoeda.quality import assess
from autoeda.reporting import LABELS, NAMES
from autoeda.services.pipeline import Table
from autoeda.settings import Settings

GREEN = "#116B5A"
ORANGE = "#E48152"
INK = "#182F32"
MUTED = "#506866"
PALE = "#EAF5F1"
LINE = "#DCE8E4"
LEFT, RIGHT = 38, 557


@cache
def _fonts() -> tuple[str, str]:
    folder = Path(os.environ.get("WINDIR", "C:/Windows")) / "Fonts"
    regular, bold = folder / "malgun.ttf", folder / "malgunbd.ttf"
    if regular.is_file():
        pdfmetrics.registerFont(TTFont("EDA-Regular", str(regular)))
        pdfmetrics.registerFont(TTFont("EDA-Bold", str(bold if bold.is_file() else regular)))
        return "EDA-Regular", "EDA-Bold"
    pdfmetrics.registerFont(UnicodeCIDFont("HYSMyeongJo-Medium"))
    return "HYSMyeongJo-Medium", "HYSMyeongJo-Medium"


def _text(
    c: Canvas,
    x: float,
    y: float,
    value: str,
    size: float = 9,
    color: str = INK,
    *,
    bold: bool = False,
    right: bool = False,
    limit: float = 519,
) -> None:
    font = _fonts()[int(bold)]
    value = " ".join(value.split())
    if pdfmetrics.stringWidth(value, font, size) > limit:
        value = value[: int(limit / size * 3)]
        while value and pdfmetrics.stringWidth(value + "...", font, size) > limit:
            value = value[:-1]
        value += "..."
    c.setFillColor(color)
    c.setFont(font, size)
    (c.drawRightString if right else c.drawString)(x, y, value)


def _bar(c: Canvas, x: float, y: float, w: float, h: float, color: str) -> None:
    c.setFillColor(color)
    c.rect(x, y, w, h, stroke=0, fill=1)


def _page(c: Canvas, name: str, section: str) -> None:
    _bar(c, LEFT, 800, 4, 7, ORANGE)
    _bar(c, LEFT + 6, 800, 4, 11, GREEN)
    _bar(c, LEFT + 12, 800, 4, 16, GREEN)
    _text(c, 61, 800, "AutoEDA", 13, GREEN, bold=True)
    _text(c, 129, 800, section, 9, MUTED)
    _text(c, RIGHT, 800, name, 9, MUTED, right=True, limit=296)
    for y in (787, 49):
        _bar(c, LEFT, y, 519, 0.7, LINE)
    _text(c, LEFT, 31, "AutoEDA    /    원본 행을 제외한 집계 보고서", 8, MUTED)
    _text(c, RIGHT, 31, f"{c.getPageNumber():02d}", 9, GREEN, right=True, bold=True)


def _number(x: float | None) -> str:
    if x is None or not math.isfinite(x):
        return "-"
    if abs(x) >= 1e7 or 0 < abs(x) < 0.01:
        return f"{x:.2e}"
    return f"{x:,.2f}".rstrip("0").rstrip(".")


def _distribution(c: Canvas, table: Table) -> None:
    numeric = [p for p in table.profiles.values() if p.semantic in NUMERIC and p.unique > 1]
    if numeric:
        p = max(numeric, key=lambda t: t.unique)
        values = table.clean[p.name].drop_nulls().to_numpy().astype(float)
        values = values[np.isfinite(values)]
        if (
            len(values) > 1
            and values.min() < values.max()
            and math.isfinite(float(values.max()) - float(values.min()))
        ):
            n = min(16, max(4, math.ceil(math.log2(len(values))) + 1))
            edges = np.linspace(values.min(), values.max(), n + 1)
            counts, _ = np.histogram(values, bins=edges)
            _text(c, LEFT, 256, f"수치 분포   /   {p.name}", 14, bold=True, limit=350)
            _text(c, RIGHT, 256, f"유효값 {len(values):,}개   ·   등간격 {n}구간", 9, MUTED, right=True)
            peak = int(counts.max())
            for value in (0, peak):
                y = 130 + 83 * value / peak
                _text(c, 75, y - 3, f"{value:,}", 8, MUTED, right=True)
                _bar(c, 84, y, 473, 0.7, LINE)
            for i, count in enumerate(counts):
                if count:
                    w = 473 / n
                    h = 83 * count / peak
                    _bar(c, 84 + i * w + 1.5, 130, w - 3, h, ORANGE if count == peak else GREEN)
                    _text(
                        c, 84 + (i + 1) * w - 2, 135 + h, f"{count:,}", 8, MUTED, right=True, limit=w - 2
                    )
            for i in (0, n // 2, n):
                _text(c, 84 + 473 * i / n, 114, _number(edges[i]), 8, MUTED, right=i == n)
            _text(
                c,
                LEFT,
                88,
                "고유값이 가장 많은 수치 열을 선택했습니다. 막대 높이는 빈도이며 주황색은 최빈 구간입니다.",
                8.5,
                MUTED,
            )
            return
    _text(c, LEFT, 256, "의미 유형별 열 수", 14, bold=True)
    counts_by_type = Counter(p.semantic for p in table.profiles.values())
    for i, (kind, columns) in enumerate(counts_by_type.most_common(6)):
        y = 226 - 22 * i
        _text(c, LEFT, y, LABELS.get(kind, kind))
        _bar(c, 140, y, 362, 7, PALE)
        _bar(c, 140, y, 362 * columns / len(table.profiles), 7, GREEN)
        _text(c, RIGHT, y, f"{columns:,}개", right=True)
    _text(
        c,
        LEFT,
        88,
        "분포를 비교할 수 있는 수치 열이 없어 열 수 기준 상위 6개 유형을 표시합니다.",
        8.5,
        MUTED,
    )


def _summary(c: Canvas, table: Table, config: Settings) -> None:
    q = table.quality or assess(table.raw, table.clean, table.profiles, weights=config.weights)
    _text(c, LEFT, 739, "데이터 분석 요약", 24, bold=True)
    _text(c, RIGHT, 761, "종합 품질 점수   /   100", 9, MUTED, right=True)
    _text(
        c,
        RIGHT,
        730,
        f"{q['score']:.1f}" if q["score"] is not None else "해당 없음",
        24,
        GREEN,
        bold=True,
        right=True,
    )
    _bar(c, LEFT, 640, 519, 66, PALE)
    kpis = (
        ("전체 행", f"{table.raw.height:,}"),
        ("전체 열", f"{table.raw.width:,}"),
        ("빈칸 비율", f"{table.missing_rate:.2%}" if table.raw.height else "-"),
        ("중복 행", f"{q['duplicates']:,}"),
        ("이상치 후보 · 셀", f"{table.outliers:,}"),
    )
    for i, (label, value) in enumerate(kpis):
        x = 53 + 103 * i
        _text(c, x, 683, label, 9, MUTED)
        _text(c, x, 658, value, 15 if len(value) < 9 else 12, GREEN, bold=True, limit=90)
    _text(c, LEFT, 606, "품질 평가", 14, bold=True)
    _text(
        c,
        RIGHT,
        606,
        "검사 가능한 항목만 중요도에 따라 반영한 참고 점수입니다.",
        8.5,
        MUTED,
        right=True,
    )
    for x, head in ((38, "평가 항목"), (178, "점수"), (226, "가중치"), (241, "계산 근거")):
        _text(c, x, 582, head, 8, MUTED, right=x in (178, 226))
    _bar(c, LEFT, 574, 519, 0.7, LINE)
    for i, (key, label) in enumerate(NAMES.items()):
        y = 555 - 24 * i
        val = q["components"][key]
        _text(c, LEFT, y, label, 8.5, bold=True)
        _bar(c, 100, y + 1, 44, 6, LINE)
        if val is not None:
            _bar(c, 100, y + 1, 44 * val / 100, 6, GREEN)
        _text(c, 178, y, f"{val:.1f}" if val is not None else "-", 8.5, GREEN, right=True, bold=True)
        _text(c, 226, y, f"{q['weights'][key]:.1%}" if val is not None else "-", 8.5, MUTED, right=True)
        _text(
            c,
            241,
            y,
            q["formulas"][key] if val is not None else "검사 대상이 없어 제외했습니다.",
            8.5,
            limit=316,
        )
    _bar(c, LEFT, 447, 519, 0.7, LINE)
    _text(c, LEFT, 416, "확인할 사항", 14, bold=True)
    issues = sorted(q["issues"], key=lambda r: (r["code"] == "duplicate_key", -r["count"]))
    notes = [(r["column"], f"{r['detail']}  ·  {r['count']:,}건") for r in issues[:3]]
    if not notes:
        notes.append(
            (
                "품질 검사",
                "검사한 범위에서 이상 항목이 발견되지 않았습니다."
                if table.raw.height
                else "분석할 행이 없습니다.",
            )
        )
    if len(notes) < 3:
        count = sum(p.confidence < config.thresholds[0] for p in table.profiles.values())
        notes.append(
            ("유형 검토", f"신뢰도가 {config.thresholds[0]:.0%} 미만인 열은 {count:,}개입니다.")
        )
    if len(notes) < 3:
        notes.append(
            ("이상치", f"1.5 IQR 기준 후보 {table.outliers:,}셀 / {table.outlier_rows:,}행 · 연도 제외")
        )
    for i, (column, detail) in enumerate(notes):
        y = 388 - i * 25
        _bar(c, LEFT, y, 3, 9, ORANGE)
        _text(c, 50, y, column, 9, GREEN, bold=True, limit=132)
        _text(c, 190, y, detail, 9, limit=367)
    _text(
        c,
        LEFT,
        308,
        "중복 식별자는 외래키일 수 있습니다. 범위 오류와 이상치는 검토 후보이며 원본에서 삭제하지 않았습니다.",
        8.4,
        MUTED,
    )
    _bar(c, LEFT, 289, 519, 0.7, LINE)
    _distribution(c, table)


def _details(c: Canvas, name: str, table: Table, config: Settings) -> None:
    entries = list(enumerate(table.profiles.values(), 1))
    numbers = [(i, p) for i, p in entries if p.semantic in NUMERIC]
    y = 0
    for numeric, rows in ((False, entries), (True, numbers)):
        if not rows:
            continue
        y -= 28
        if numeric:
            title = "수치 요약"
            subtitle = "중앙값은 순서상 가운데 값입니다. 표준편차가 클수록 평균 주변에 넓게 퍼집니다. 이상치는 확인이 필요한 값입니다."
            headers = [
                "번호",
                "열 이름",
                "유효 수",
                "평균",
                "중앙값",
                "표준편차",
                "최솟값",
                "최댓값",
                "이상치",
            ]
            widths = [29, 103, 56, 58, 58, 58, 58, 58, 41]
        else:
            title = "열별 진단"
            subtitle = f"열당 최대 {config.sample_size:,}개로 유형을 추론합니다. 결측·오류·고유값 수는 전체 행 기준입니다."
            headers = [
                "번호",
                "열 이름",
                "물리 유형",
                "의미 유형",
                "신뢰도",
                "결측",
                "오류 후보",
                "고유값",
            ]
            widths = [29, 142, 64, 72, 51, 51, 57, 53]
        first = True
        for index, p in rows:
            if y < 92 or (first and y < 170):
                c.showPage()
                _page(c, name, "열별 상세 분석")
                y = 750
                first = True
            if first:
                _text(c, LEFT, y, title, 16, bold=True)
                _text(c, LEFT, y - 19, subtitle, 8.5, MUTED)
                _bar(c, LEFT, y - 52, 519, 22, GREEN)
                y -= 45
                first = False
                header = True
            else:
                header = False
            if numeric:
                m = table.results[p.name].metrics
                fields = [
                    str(index),
                    p.name,
                    f"{m['count']:,}",
                    *(_number(m.get(k)) for k in ("mean", "median", "std", "min", "max")),
                    f"{m.get('outliers', 0):,}",
                ]
            else:
                fields = [
                    str(index),
                    p.name,
                    p.physical,
                    LABELS.get(p.semantic, p.semantic),
                    f"{p.confidence:.1%}",
                    f"{p.missing:,}",
                    f"{p.invalid:,}",
                    f"{p.unique:,}",
                ]
            for cells in [headers, fields] if header else [fields]:
                heading = cells is headers
                if not heading:
                    _bar(c, LEFT, y - 7, 519, 21, "#F1F7F5" if index % 2 else "#FFFFFF")
                x = LEFT
                for i, (value, width) in enumerate(zip(cells, widths)):
                    right = i >= (2 if numeric else 4)
                    _text(
                        c,
                        x + width - 4 if right else x + 4,
                        y,
                        value,
                        8.3,
                        "#FFFFFF" if heading else INK,
                        bold=heading,
                        right=right,
                        limit=width - 8,
                    )
                    x += width
                y -= 21
    if y >= 213:
        _text(c, LEFT, y - 29, "유형 판정 근거", 14, bold=True)
        _text(
            c,
            LEFT,
            y - 49,
            "신뢰도는 규칙의 확신도 또는 분류 모델의 추정치입니다. 근거가 다른 열 중 신뢰도가 낮은 순으로 표시합니다.",
            8.5,
            MUTED,
        )
        reasons: set[str] = set()
        for p in sorted(table.profiles.values(), key=lambda item: item.confidence):
            if p.reason in reasons:
                continue
            offset = y - 75 - 24 * len(reasons)
            _text(c, LEFT, offset, p.name, 9, GREEN, bold=True, limit=115)
            _text(c, 165, offset, p.reason, 8.5, limit=392)
            reasons.add(p.reason)
            if len(reasons) == 3:
                break


def pdf(name: str, table: Table, config: Settings) -> bytes:
    buffer = BytesIO()
    c = Canvas(buffer, pagesize=A4, pageCompression=1, invariant=1)
    c.setTitle(f"AutoEDA - {name}")
    c.setAuthor("AutoEDA")
    _page(c, name, "데이터 분석 보고서")
    _summary(c, table, config)
    _details(c, name, table, config)
    c.save()
    return buffer.getvalue()
