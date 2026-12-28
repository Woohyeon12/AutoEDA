"""Project current-year MCP statements without exposing internal identifiers."""

import json
import math
import re
import sqlite3
from collections import Counter
from pathlib import Path

import polars as pl

_MONEY = {
    "sales": "sales_base",
    "op_profit": "operating_profit_base",
    "net_profit": "net_profit_base",
    "liabilities": "total_liabilities_base",
    "equity": "total_equity_base",
    "current_assets": "base_assets",
    "current_debt": "base_liabilities",
}
_CHECKED = ("sales", "op_profit", "net_profit")
_NUMERIC = [f"{k}_million" for k in _MONEY] + ["rnd_million", "margin_pct", "avg_staff"]
_SCHEMA = {
    "stock_code": pl.String,
    "year": pl.Int64,
    **dict.fromkeys(_NUMERIC, pl.Float64),
    "source_unit": pl.String,
    "unit_status": pl.String,
    **{f"{k}_status": pl.String for k in _CHECKED},
}
_YEAR = """length(f.base_year)=4 AND f.base_year NOT GLOB '*[^0-9]*'
           AND CAST(f.base_year AS INTEGER) BETWEEN 1900 AND 2100"""


def _integer(value: object) -> int | None:
    return int(str(value)) if re.fullmatch(r"-?[0-9]{1,38}", str(value)) else None


def _references(path: Path | None) -> tuple[dict, str]:
    if path is None:
        return {}, "missing"
    try:
        entries = json.loads(path.read_text(encoding="utf-8-sig"))
        if not isinstance(entries, list) or not entries:
            return {}, "invalid"
        refs: dict = {}
        for ref in entries:
            key = ref["code"], int(ref["year"]), str(ref["unit"])
            if (
                not re.fullmatch(r"[A-Za-z0-9]{6}", key[0])
                or not re.fullmatch(r"[0-9]{4}", str(ref["year"]))
                or key[2] not in ("1", "1000", "1000000")
                or key in refs
                or type(ref["sales"]) is not int
                or type(ref["tolerance"]) is not int
                or ref["tolerance"] < 0
                or any(type(ref[k]) is not int for k in _CHECKED if k in ref)
            ):
                return {}, "invalid"
            refs[key] = ref
        return refs, "loaded"
    except FileNotFoundError:
        return {}, "missing"
    except (OSError, ValueError, TypeError, KeyError, OverflowError, RecursionError):
        return {}, "invalid"


def _rnd_in_millions(db: sqlite3.Connection) -> bool:
    # R&D has its own field unit, independent of the statement's unit column.
    try:
        raw = db.execute("SELECT data FROM biz.provenance").fetchone()
        fields = json.loads(raw[0])["fields"]["company_finance"]
        notes = [f["note"] for f in fields if f["name"] == "rnd_expenses_base"]
        return len(notes) == 1 and re.sub(r"\s+", "", notes[0]) in {
            "연구개발비(백만원단위)",
            "연구개발비(백만원)",
        }
    except (sqlite3.OperationalError, ValueError, TypeError, KeyError, RecursionError):
        return False


def finance(db: sqlite3.Connection, checks: Path | None) -> tuple[pl.DataFrame, dict]:
    """Read the attached biz snapshot. A reference is a check, never a replacement value."""
    total, valid_year = db.execute(
        f"SELECT count(*), count(*) FILTER (WHERE {_YEAR}) FROM biz.company_finance f"
    ).fetchone()
    records = db.execute(f"""
        SELECT f.stock_code, CAST(f.base_year AS INTEGER) AS year, f.unit,
               f.rnd_expenses_base, f.avg_employee_cnt,
               {", ".join("f." + field for field in _MONEY.values())}
        FROM biz.company_finance f
        JOIN (SELECT DISTINCT stock_code, business_number FROM biz.company_info
              WHERE length(business_number)=10 AND business_number NOT GLOB '*[^0-9]*') i
        USING (stock_code, business_number)
        WHERE {_YEAR} AND length(f.stock_code)=6 AND f.stock_code NOT GLOB '*[^0-9A-Za-z]*'
        ORDER BY f.stock_code, year
    """).fetchall()
    counts = Counter((r["stock_code"], r["year"]) for r in records)
    unique = {
        (r["stock_code"], r["year"], r["unit"]): r
        for r in records
        if counts[r["stock_code"], r["year"]] == 1
    }
    refs, checks_status = _references(checks)
    verified: dict[tuple[int, str], bool] = {}
    individual: dict[tuple[str, int, str], dict[str, bool]] = {}
    for key, ref in refs.items():
        if key not in unique:
            continue
        _, year, unit = key
        result = {}
        for metric in _CHECKED:
            if metric in ref:
                value = _integer(unique[key][_MONEY[metric]])
                result[metric] = (
                    value is not None and abs(value * int(unit) - ref[metric]) <= ref["tolerance"]
                )
        # Every sales sample must agree for this year and unit. Profits are checked individually.
        verified[year, unit] = verified.get((year, unit), True) and result["sales"]
        individual[key] = result

    rnd_verified = _rnd_in_millions(db)
    rows: list[dict] = []
    for key, rec in unique.items():
        code, year, unit = key
        usable = verified.get((year, unit), False)
        status = "verified" if usable else ("unverified" if unit else "missing")
        row: dict = {
            "stock_code": code,
            "year": year,
            "source_unit": unit or None,
            "unit_status": status,
        }
        for metric, field in _MONEY.items():
            raw = rec[field]
            value = _integer(raw)
            match = individual.get(key, {}).get(metric)
            row[f"{metric}_million"] = (
                round(value * int(unit) / 1_000_000, 6)
                if usable and value is not None and match is not False
                else None
            )
            if metric in _CHECKED:
                if match is False:
                    reason = "mismatch"
                elif value is None:
                    reason = "missing" if raw in (None, "") else "invalid"
                elif not usable:
                    reason = "unit_unverified"
                else:
                    reason = "matched" if match else "group_only"
                row[f"{metric}_status"] = reason
        sales, profit = row["sales_million"], row["op_profit_million"]
        row["margin_pct"] = (
            round(100 * profit / sales, 2) if sales and sales > 0 and profit is not None else None
        )
        row["rnd_million"] = _integer(rec["rnd_expenses_base"]) if rnd_verified else None
        try:
            staff = float(rec["avg_employee_cnt"])
            row["avg_staff"] = staff if math.isfinite(staff) and staff >= 0 else None
        except (TypeError, ValueError):
            row["avg_staff"] = None
        rows.append(row)
    frame = pl.DataFrame(rows, schema=_SCHEMA)
    statuses = Counter(frame["unit_status"])
    mismatches = {k: sum(test.get(k) is False for test in individual.values()) for k in _CHECKED}
    return frame, {
        "source_rows": total,
        "rows": frame.height,
        "invalid_year": total - valid_year,
        "unmatched_company": valid_year - len(records),
        "duplicate_rows": len(records) - frame.height,
        "checks_status": checks_status,
        "checks_matched": len(individual),
        "checks_unavailable": len(refs) - len(individual),
        "verified_groups": sum(verified.values()),
        "verified_year_units": sorted(f"{y}/{u}" for (y, u), ok in verified.items() if ok),
        "verified_rows": statuses["verified"],
        "missing_unit": statuses["missing"],
        "unverified_unit": statuses["unverified"],
        "mismatches": sum(mismatches.values()),
        "mismatches_by_metric": mismatches,
        "rnd_unit_verified": rnd_verified,
        "negative_rnd": (frame["rnd_million"] < 0).sum(),
        "coverage": {k: frame.height - frame[k].null_count() for k in _NUMERIC},
    }
