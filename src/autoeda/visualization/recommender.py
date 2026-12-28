from autoeda.domain import CATEGORIES, NUMERIC


def recommend(kind, metrics, config):
    n, unique = metrics["count"], metrics["unique"]
    if not n:
        return ()
    candidates = []
    q = max(0, 1 - (metrics["missing"] + metrics["invalid"]) / max(1, metrics["total"]))

    def add(chart, t=1.0, d=1.0, c=1.0, r=1.0):
        parts = [t, d, c, q, r]
        candidates.append(
            dict(
                chart=chart,
                score=round(100 * sum(v * w for v, w in zip(parts, config.chart_weights)), 1),
                T=t,
                D=d,
                C=c,
                Q=round(q, 3),
                R=r,
            )
        )

    if metrics.get("precision") == "year":
        add("timeline")
    elif kind in NUMERIC:
        few = unique <= config.top_n
        if few:
            add("bar")
        add("histogram", d=0.55 if few else 1.0, c=1.0 if unique > 4 else 0.5)
        add("box", d=1.0 if metrics.get("outliers") else 0.8, r=0.95)
        add("ecdf", t=0.95, r=0.85)
        if n >= 8 and unique >= 4 and metrics.get("std"):
            add("qq", t=0.85, c=0.8, r=0.65)
        if n >= 30 and unique >= 8 and metrics.get("std"):
            add("violin", t=0.85, r=0.7)
            add("kde", t=0.87, d=0.55 if kind == "discrete" else 0.9, r=0.8)
        if kind == "discrete" and few:
            add("pareto", t=0.9)
    elif kind in CATEGORIES:
        add("bar", c=min(1, config.top_n / max(1, unique)))
        if kind == "boolean":
            add("stack")
        else:
            add("pareto", d=0.9, c=0.8)
            add("tree", t=0.85, r=0.8)
    elif kind in {"datetime", "time"}:
        if kind == "datetime":
            add("timeline")
            if metrics.get("precision") != "month":
                add("calendar", r=0.78)
        if kind == "time" or metrics.get("precision") == "datetime":
            add("hour", d=0.8)
    elif kind in {"identifier", "image", "url", "email"}:
        add("duplicates")
    elif kind == "text":
        add("length")
    return tuple(sorted(candidates, key=lambda item: -item["score"]))
