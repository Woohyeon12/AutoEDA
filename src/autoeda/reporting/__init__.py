import csv
import html
import io
import json
import math
import platform
import re
from dataclasses import asdict
from datetime import date, datetime, timezone
from importlib.metadata import version

import polars as pl

from autoeda import __version__

NAMES = {
    "completeness": "완전성",
    "validity": "유효성",
    "uniqueness": "유일성",
    "consistency": "일관성",
    "integrity": "참조 무결성",
}
LABELS = {
    "continuous": "연속 수치",
    "discrete": "이산 수치",
    "categorical": "범주",
    "ordinal": "순서형",
    "normalized": "정규화 범주",
    "text": "자연어",
    "identifier": "식별자",
    "datetime": "날짜·시간",
    "time": "시간",
    "image": "이미지",
    "latitude": "위도",
    "longitude": "경도",
    "currency": "통화",
    "percent": "백분율",
    "url": "URL",
    "email": "이메일",
    "json": "JSON",
    "list": "목록",
    "mixed": "혼합",
    "unknown": "미확정",
    "empty": "결측 열",
    "boolean": "이진형",
}


def summary(table):
    rows = []
    for key, p in table.profiles.items():
        m = table.results[key].metrics
        rows.append(
            {
                "열 이름": key,
                "물리형": p.physical,
                "의미 유형": LABELS[p.semantic],
                "신뢰도(%)": round(p.confidence * 100, 1),
                "고유값": p.unique,
                "결측": p.missing,
                "검토": p.invalid,
                "평균": m.get("mean"),
                "중앙값": m.get("median"),
                "이상치 후보": m.get("outliers"),
                "판단 근거": p.reason,
            }
        )
    return rows


def quality_rows(table):
    q = table.quality
    meaning = {
        "completeness": "값이 채워진 정도",
        "validity": "정해진 형식과 범위에 맞는 정도",
        "uniqueness": "행이 중복되지 않는 정도",
        "consistency": "표기가 일정한 정도",
        "integrity": "다른 표에서 짝을 찾은 정도",
    }
    return [
        {
            "항목": f"{meaning[k]} ({NAMES[k]})",
            "점수": round(v, 2) if v is not None else None,
            "가중치(%)": round(q["weights"][k] * 100, 1),
            "산식": q["formulas"][k],
        }
        for k, v in q["components"].items()
    ]


def safe_json(v):
    if isinstance(v, float) and not math.isfinite(v):
        return None
    if isinstance(v, dict):
        return {str(k): safe_json(val) for k, val in v.items()}
    if isinstance(v, (list, tuple)):
        return [safe_json(val) for val in v]
    if isinstance(v, date):
        return v.isoformat()
    if isinstance(v, pl.DataFrame):
        return safe_json(v.to_dicts())
    if hasattr(v, "tolist"):
        return safe_json(v.tolist())
    return v


def json_report(name, table, config, extras):
    result = {
        "table": name,
        "source": table.source.description,
        "fingerprint": table.source.digest,
        "at": datetime.now(timezone.utc),
        "app": __version__,
        "python": platform.python_version(),
        "libraries": {
            k: version(k)
            for k in ("polars", "numpy", "duckdb", "scipy", "statsmodels", "scikit-learn", "plotly")
        },
        "shape": table.raw.shape,
        "outlier_cells": table.outliers,
        "outlier_rows": table.outlier_rows,
        "settings": config.model_dump(),
        "overrides": table.overrides,
        "columns": [asdict(p) for p in table.profiles.values()],
        "analysis": [asdict(r) for r in table.results.values()],
        "quality": table.quality,
        "additional": extras,
    }
    return json.dumps(
        safe_json(result), ensure_ascii=False, allow_nan=False, default=str, indent=2
    ).encode()


def csv_report(table):
    rows = summary(table)
    buffer = io.StringIO()
    writer = csv.DictWriter(buffer, fieldnames=list(rows[0]))
    writer.writeheader()
    for row in rows:
        writer.writerow(
            {
                k: "'" + v if isinstance(v, str) and re.match(r"^\s*[=+\-@＝＋－＠]", v) else v
                for k, v in row.items()
            }
        )
    return buffer.getvalue().encode("utf-8-sig")


def html_report(name, table, config):
    from plotly.offline import get_plotlyjs

    from autoeda.visualization.charts import LABELS as chart_names
    from autoeda.visualization.charts import build

    def esc(value):
        return html.escape(str(value)) if value is not None else "—"

    def grid(rows):
        if not rows:
            return "<p>해당 항목 없음</p>"
        titles = "".join(f"<th>{esc(k)}</th>" for k in rows[0])
        body = "".join(
            "<tr>" + "".join(f"<td>{esc(v)}</td>" for v in row.values()) + "</tr>" for row in rows
        )
        return f"<div><table><tr>{titles}</tr>{body}</table></div>"

    charts: list[str] = []
    for col, r in table.results.items():
        if r.charts and r.charts[0]["chart"] in {"bar", "histogram", "length", "timeline"}:
            kind = r.charts[0]["chart"]
            plot = build(table.clean[col], kind, config)
            if kind == "timeline":
                plot.fig.update_yaxes(title_text="관측 행 수")
            spec = plot.fig.to_json().replace("<", r"\u003c").replace(">", r"\u003e")
            idx = len(charts)
            charts.append(
                f'<h3>{esc(col)} · {chart_names[kind]}</h3><div id="c{idx}"></div>'
                f'<script>Plotly.newPlot("c{idx}",{spec});</script><p>{esc(plot.note)}</p>'
            )
            if len(charts) == 4:
                break
    quality = table.quality
    result = f"""<!doctype html><html lang="ko"><meta charset="utf-8">
    <meta http-equiv="Content-Security-Policy" content="default-src 'none'; script-src 'unsafe-inline' 'unsafe-eval'; style-src 'unsafe-inline'; img-src data: blob:; font-src data:">
    <title>AutoEDA · {esc(name)}</title>
    <style>body{{font:15px/1.65 'Malgun Gothic',sans-serif;max-width:1100px;margin:4% auto;padding:0 3%;color:#20373d}}
    h1,h2,h3,b{{color:#116B5A}}h2{{border-top:1px solid #cbdcd6;padding-top:20px;margin-top:34px}}
    div{{overflow:auto}}table{{border-collapse:collapse;font-size:13px;width:100%}}
    th,td{{border-bottom:1px solid #dee7e3;text-align:left;padding:9px;white-space:nowrap}}
    th{{background:#edf4f0}}p{{color:#526d72}}section{{background:#edf4f0;padding:18px}}</style>
    <script>{get_plotlyjs() if charts else ""}</script><b>AUTOEDA &nbsp; / &nbsp; LOCAL</b><h1>{esc(name)}</h1>
    <p>{esc(table.source.description)}</p><section>{table.raw.height:,}행 · {table.raw.width}열　 결측 {table.missing_rate:.2%}　 중복 {quality["duplicates"]:,}행　 이상치 후보 {table.outliers:,}셀 / {table.outlier_rows:,}행　 품질 {esc(quality["score"])}</section>
    <h2>품질 산식</h2>{grid(quality_rows(table))}<h2>검토할 항목</h2>{grid(quality["issues"])}
    <h2>열별 프로필</h2>{grid(summary(table))}
    <p>중앙값은 크기순으로 놓은 값의 가운데입니다. 가운데 절반이 차지하는 폭(IQR)의 1.5배보다 구간 양 끝에서 더 멀리 떨어진 값을 이상치 후보로 봅니다. 연도는 제외합니다. 이 폭이 0이면 중심값과 다른 모든 값이 후보가 됩니다. 반복된 코드는 다른 표와 연결하는 데 쓰일 수 있습니다. 원본은 유지합니다.</p>
    {"".join(charts)}<h2>재현 정보</h2><p>AutoEDA {__version__} · {esc(table.source.digest)}</p>
    <pre>{esc(config.model_dump_json(indent=2))}</pre></html>"""
    return result.encode()


def export(kind, name, table, config, extras=None):
    if kind == "json":
        return json_report(name, table, config, extras or {})
    if kind == "html":
        return html_report(name, table, config)
    if kind == "csv":
        return csv_report(table)
    if kind == "pdf":
        from .pdf import pdf

        return pdf(name, table, config)
    raise ValueError("지원하지 않는 보고서 형식입니다.")
