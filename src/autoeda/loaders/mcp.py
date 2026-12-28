"""Read the private MCP snapshot through fixed projections, outside the user SQL engine."""

import json
import os
import sqlite3
from contextlib import closing, contextmanager
from pathlib import Path

import polars as pl
import psutil

from autoeda.loaders import Source, derived
from autoeda.loaders.catalog import schema
from autoeda.settings import ROOT
from autoeda.vision import local_root

TITLES = {
    "monthly": "월별 뉴스·특허",
    "annual": "연도별 문서",
    "company_year": "기업별 연간 지표",
    "finance": "재무",
    "companies": "기업 명부",
    "tech": "기술·인력",
    "news": "뉴스",
    "patents": "특허 문서",
    "papers": "논문",
    "filings": "기업별 출원",
    "patent_owners": "특허 출원인",
    "document_link": "기업·문서 연결",
}
RULES = {
    "monthly": "월별 수록 건수 · 기사 게시일과 특허 문서의 일자 기준 · 월초 날짜 표시",
    "annual": "연도별 수록 건수 · 출원인별 출원 건수와 구분",
    "company_year": "종목·연도당 한 행 · 공동출원은 기업별 계산 · 뉴스 제목 및 논문 소속 연결 표본 · 금액 백만원",
    "companies": "기업 명부 · 규모는 명칭과 코드가 확인된 별도 명부만 사용",
    "finance": "표본으로 단위를 대조한 그룹의 금액 · 백만원 · 연구개발비는 별도 필드 기준 · 평균 인원은 원천 기재값",
    "tech": "기업 기술 정보 · 기술인력 수가 전체 인원을 넘으면 비율 제외",
}
DOCUMENTS = {
    "news": ("uid AS news_id,date,title,media,origin", "body", "date"),
    "patents": ("number AS patent_id,date,title", "abstract,solution", "date"),
    "papers": ("cn AS paper_id,year,title,keyword,citations,origin", "abstract,affiliation", "year"),
    "filings": ("code AS stock_code,year,number AS patent_id", "", "year"),
    "patent_owners": ("code AS stock_code,number AS patent_id", "", ""),
    "document_link": ("code AS stock_code,year,kind,doc AS document_id", "", "year"),
}


def locate() -> tuple[Path, Path | None]:
    base = Path(os.environ.get("MCP_DATA_DIR", Path.home() / "AppData/Local/KTL/MCP-Test"))
    path = os.getenv("MCP_FINANCE_CHECKS")
    options = (
        [Path(path)]
        if path
        else [base / "finance_checks.json", ROOT.parent / "ktl-mcp-chat/snapshot/finance_checks.json"]
    )
    return base, next(
        (p for p in options if not str(p).startswith(("\\\\", "//")) and p.is_file()), None
    )


@contextmanager
def opened(root: Path, *, business=True):
    base = local_root(root)

    def uri(filename):
        path = base / filename
        if path.is_symlink() or not path.is_file():
            raise ValueError(f"{filename} 파일을 확인하세요.")
        if path.with_suffix(".sqlite-wal").exists() or path.with_suffix(".sqlite-journal").exists():
            raise ValueError("기록 중인 DB는 열지 않습니다. 완료된 사본을 사용하세요.")
        return path.as_uri() + "?mode=ro&immutable=1"

    with closing(sqlite3.connect(uri("test.sqlite"), uri=True)) as db:
        db.row_factory = sqlite3.Row
        db.execute("PRAGMA trusted_schema=OFF")
        db.execute("PRAGMA temp_store=MEMORY")
        db.execute("PRAGMA query_only=ON")
        if business:
            db.execute("ATTACH DATABASE ? AS biz", (uri("companies.sqlite"),))
            ix = json.loads(db.execute("SELECT data FROM biz.business_index").fetchone()[0])
            meta = json.loads(db.execute("SELECT data FROM biz.provenance").fetchone()[0])
            if ix["source"] != meta["sha256"] or ix["corpus"] != coverage(db)["release"]:
                raise ValueError("기업·문서 사본 버전이 다릅니다. 같은 시점의 사본을 사용하세요.")
        yield db


def coverage(db):
    return json.loads(db.execute("SELECT value FROM metadata WHERE key='coverage'").fetchone()[0])


def query(db, sql, params=()):
    cursor = db.execute(sql, params)
    names = [f[0] for f in cursor.description]
    chunks = []
    while chunk := cursor.fetchmany(8192):
        chunks.append(
            pl.DataFrame(
                [tuple(row) for row in chunk], schema=names, orient="row", infer_schema_length=None
            )
        )
    return (
        pl.concat(chunks, how="vertical_relaxed", rechunk=True) if chunks else pl.DataFrame(schema=names)
    )


def monthly(db):
    parts = []
    for kind, key in [("news", "news_count"), ("patents", "patent_count")]:
        parts.append(
            query(
                db, f"SELECT substr(date,1,7)||'-01' AS month,count(*) AS {key} FROM {kind} GROUP BY 1"
            )
        )
    return parts[0].join(parts[1], on="month", how="full", coalesce=True, validate="1:1").sort("month")


def annual(db, months):
    docs = (
        months.with_columns(year=pl.col("month").str.head(4).cast(pl.Int64))
        .group_by("year")
        .agg(
            [
                pl.when(pl.col(k).count() > 0).then(pl.col(k).sum()).alias(k)
                for k in ("news_count", "patent_count")
            ]
        )
    )
    papers = query(db, "SELECT year,count(*) AS paper_count FROM papers GROUP BY year")
    return docs.join(papers, on="year", how="full", coalesce=True, validate="1:1").sort("year")


def technology(db):
    tech = query(
        db,
        """SELECT t.stock_code, t.base_year AS year,t.total_employees AS employees,
        t.total_technical_staff AS tech_staff, t.has_research_institute AS institute,
        t.design_registration_count AS designs,t.tech_development_count_3_years AS developments_3y,
        t.tech_commercialization_count_3_years AS transfers_3y
        FROM biz.company_tech_info t JOIN biz.company_info i
        ON t.stock_code=i.stock_code AND i.business_number=t.business_number
        WHERE i.business_number<>'' AND t.base_year GLOB '[12][0-9][0-9][0-9]' ORDER BY 1,2""",
    )
    tech = tech.with_columns(pl.exclude(["stock_code", "institute"]).cast(pl.Int64, strict=False))
    ok = pl.col("tech_staff").is_between(0, pl.col("employees")) & (pl.col("employees") > 0)
    return tech.with_columns(
        tech_ratio_pct=pl.when(ok).then(100 * pl.col("tech_staff") / pl.col("employees"))
    )


def snapshot(root: Path, checks: Path | None) -> tuple[dict[str, Source], dict]:
    from autoeda.loaders.finance import finance

    with opened(root) as db:
        info = coverage(db)
        ix = json.loads(db.execute("SELECT data FROM biz.business_index").fetchone()[0])
        months = monthly(db)
        years = annual(db, months)
        companies = query(
            db,
            """SELECT stock_code,comp_name AS company,sector,market,s.size,industry,main_products
                               FROM biz.company_info i LEFT JOIN biz.size_reference s ON i.stock_code=s.code
                               ORDER BY stock_code""",
        )
        money, money_meta = finance(db, checks)
        tech = technology(db)
        linked = query(
            db,
            """
        WITH metrics AS (
          SELECT code,year,count(DISTINCT number) AS filing_count,NULL AS news_count,NULL AS paper_count
          FROM filings GROUP BY code,year
          UNION ALL
          SELECT code,year,NULL,count(DISTINCT CASE WHEN kind='news' THEN doc END),
                                   count(DISTINCT CASE WHEN kind='paper' THEN doc END)
          FROM biz.document_link GROUP BY code,year
        )
        SELECT code AS stock_code,year,max(filing_count) AS filing_count,
               nullif(max(news_count),0) AS news_count,nullif(max(paper_count),0) AS paper_count
        FROM metrics GROUP BY code,year ORDER BY code,year""",
        )
        linked = linked.join(
            companies.select("stock_code", "company", "sector"),
            on="stock_code",
            how="left",
            validate="m:1",
        ).join(
            money.select("stock_code", "year", "sales_million", "op_profit_million", "rnd_million"),
            on=["stock_code", "year"],
            how="left",
            validate="1:1",
        )
        filings = db.execute("SELECT count(*),count(DISTINCT number) FROM filings").fetchone()
        counts = {k: int(years[k + "_count"].sum()) for k in ("news", "paper", "patent")}
        counts.update(
            companies=len(companies),
            finance=money_meta["source_rows"],
            tech=len(tech),
            filings=filings[0],
            unique_filings=filings[1],
        )
        link_range = db.execute("SELECT min(year),max(year) FROM biz.document_link").fetchone()
        meta = {
            "counts": counts,
            "ranges": {**info["ranges"], "document_link": list(link_range) if link_range[0] else None},
            "release": info["release"],
            "index": ix["release"],
            "finance": money_meta,
            "links": ix["links"],
            "tech_inconsistent": tech.filter(pl.col("tech_staff") > pl.col("employees")).height,
        }
        frames = dict(
            monthly=months,
            annual=years,
            company_year=linked,
            finance=money,
            companies=companies,
            tech=tech,
        )
        return {
            k: derived(v, RULES[k], contract=schema(v), origin="MCP 사본") for k, v in frames.items()
        }, meta


def read_documents(
    root: Path,
    kind: str,
    *,
    year: int | None = None,
    month: int | None = None,
    term: str = "",
    full_text: bool = False,
) -> Source:
    if kind not in DOCUMENTS:
        raise ValueError("등록된 자료를 선택하세요.")
    fields, body, period = DOCUMENTS[kind]
    conditions = []
    params: list = []
    if month is not None and (not year or not 1 <= month <= 12 or period != "date"):
        raise ValueError("월 선택은 날짜가 있는 문서에만 적용됩니다.")
    if year is not None:
        if not period or not 1000 <= year <= 9999:
            raise ValueError("지원하지 않는 기간입니다.")
        if period == "date":
            conditions.append("date>=? AND date<?")
            start = month or 1
            stop = f"{year + 1}-01-01" if month in (None, 12) else f"{year}-{start + 1:02d}-01"
            params.extend([f"{year}-{start:02d}-01", stop])
        else:
            conditions.append("year=?")
            params.append(year)
    if term:
        if not body or len(term) > 128:
            raise ValueError("제목 검색은 문서에만 지원합니다. 최대 128자입니다.")
        conditions.append("instr(lower(title),lower(?))>0")
        params.append(term)
    if full_text and body:
        fields += "," + body
    where = " WHERE " + " AND ".join(conditions) if conditions else ""
    src = "biz.document_link" if kind == "document_link" else kind
    with opened(root, business=kind == "document_link") as db:
        count = db.execute(f"SELECT count(*) FROM {src}{where}", params).fetchone()[0]
        if count * (40_000 if full_text else 4_000) > psutil.virtual_memory().available:
            raise ValueError("가용 메모리가 부족합니다. 연도 또는 제목으로 범위를 줄여 주세요.")
        frame = query(db, f"SELECT {fields} FROM {src}{where}", params)
    span = f"{year}-{month:02d}" if month else year or "전체 연도"
    return derived(
        frame,
        f"{TITLES[kind]} · {span} · 제목 {term or '전체'} · {'본문 포함' if full_text else '목록'}",
        contract=schema(frame),
        origin="MCP 사본",
    )
