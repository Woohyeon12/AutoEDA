KNOWN = {
    "stock_code": "identifier",
    "company": "categorical",
    "sector": "categorical",
    "market": "categorical",
    "size": "categorical",
    "industry": "categorical",
    "main_products": "text",
    "month": "datetime",
    "year": "discrete",
    "date": "datetime",
    "title": "text",
    "news_id": "identifier",
    "paper_id": "identifier",
    "patent_id": "identifier",
    "document_id": "identifier",
    "abstract": "text",
    "solution": "text",
    "body": "text",
    "keyword": "text",
    "origin": "categorical",
    "media": "categorical",
    "affiliation": "text",
    "source_unit": "categorical",
    "institute": "categorical",
    "kind": "categorical",
}


def schema(frame):
    """MCP source contracts override generic guesses, e.g. monotone year or business codes."""
    result = {}
    for name, dtype in frame.schema.items():
        if name in KNOWN:
            result[name] = KNOWN[name]
        elif name.endswith("_status"):
            result[name] = "categorical"
        elif dtype.is_numeric():
            result[name] = "discrete" if dtype.is_integer() else "continuous"
    return result
