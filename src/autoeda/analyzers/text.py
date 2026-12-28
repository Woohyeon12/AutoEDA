"""Offline document analysis. Row numbers are one-based source positions."""

import re
import unicodedata
from collections import Counter
from dataclasses import dataclass
from functools import cache
from itertools import combinations, pairwise
from typing import Any

import numpy as np
import polars as pl
from sklearn.cluster import KMeans
from sklearn.decomposition import LatentDirichletAllocation
from sklearn.feature_extraction.text import CountVectorizer, TfidfTransformer
from threadpoolctl import threadpool_limits

from autoeda.settings import Settings

KOREAN = re.compile("[가-힣ㄱ-ㅎㅏ-ㅣ]")
WORD = re.compile(r"[^\W_]+(?:['’-][^\W_]+)*")
MAX_CHARS = 4096


@cache
def _kiwi() -> Any:
    from kiwipiepy import Kiwi

    return Kiwi(num_workers=1)


def _tokens(text: str, kiwi: Any, stopwords: set[str]) -> list[str]:
    value = unicodedata.normalize("NFKC", text).casefold()
    if kiwi is not None and KOREAN.search(value):
        words = [
            t.form
            for t in kiwi.tokenize(value)
            if t.tag.startswith(("NN", "VV", "VA", "MAG", "XR", "SL", "SN"))
        ]
    else:
        words = WORD.findall(value)
    return [w for w in words if w not in stopwords and w.strip()]


@dataclass
class TextResult:
    summary: dict[str, Any]
    documents: pl.DataFrame
    tokens: list[list[str]]
    matrix: Any = None

    def similar(self, row_id: int, limit: int = 10) -> list[dict[str, Any]]:
        """Cosine similarity to one document without a dense all-pairs matrix."""
        if self.matrix is None:
            return []
        rows = self.documents["row_id"].to_list()
        index = rows.index(row_id)
        scores = (self.matrix @ self.matrix[index].T).toarray().ravel()
        scores[index] = 0
        return [
            {"row_id": rows[i], "cosine": min(1.0, round(float(scores[i]), 6))}
            for i in np.argsort(-scores, kind="stable")[:limit]
            if scores[i] > 0
        ]


def _network(tokens: list[list[str]], top: set[str]) -> list[dict[str, Any]]:
    pairs: Counter[tuple[str, str]] = Counter()
    support: Counter[str] = Counter()
    for t in tokens:
        words = sorted(top.intersection(t))
        support.update(words)
        pairs.update(combinations(words, 2))
    return [
        {"a": a, "b": b, "documents": n, "lift": round(n * len(tokens) / (support[a] * support[b]), 3)}
        for (a, b), n in pairs.most_common(40)
    ]


def analyze_text(series: pl.Series, config: Settings) -> TextResult:
    """Sample non-null documents, retain source positions and never transmit content."""
    ids = series.is_not_null().arg_true().to_numpy()
    total = len(ids)
    if total > config.max_documents:
        ids = np.sort(
            np.random.default_rng(config.seed).choice(ids, config.max_documents, replace=False)
        )
    values = series.gather(ids)
    lengths = values.str.len_chars()
    texts = values.str.slice(0, MAX_CHARS).to_list()
    kiwi = None
    tokenizer = "정규식"
    if any(KOREAN.search(s) for s in texts):
        try:
            kiwi = _kiwi()
            tokenizer = "Kiwi · 정규식"
        except (ImportError, OSError, RuntimeError, ValueError):
            tokenizer = "정규식 (Kiwi 로딩 실패)"
    stopwords = {w.casefold() for w in config.stopwords}
    tokens = [_tokens(s, kiwi, stopwords) for s in texts]
    counts = Counter(word for doc in tokens for word in doc)
    bigrams = Counter(" ".join(pair) for doc in tokens for pair in pairwise(doc))
    trigrams = Counter(" ".join(triple) for doc in tokens for triple in zip(doc, doc[1:], doc[2:]))
    lexicon = {w.casefold(): score for w, score in config.sentiment.items()}
    scores = [sum((lexicon.get(w, 0.0) for w in doc), 0.0) for doc in tokens]
    tones = ["긍정" if s > 0 else "부정" if s < 0 else "중립·미판정" for s in scores]
    docs = pl.DataFrame(
        {
            "row_id": ids + 1,
            "length": lengths,
            "tokens": [len(t) for t in tokens],
            "score": scores,
            "sentiment": tones,
        }
    )
    top = config.top_n
    result = TextResult(
        {
            "column": series.name,
            "available": total,
            "sample": len(ids),
            "no_tokens": sum(not t for t in tokens),
            "tokenizer": tokenizer,
            "truncated": int((lengths > MAX_CHARS).sum()),
            "mean_length": lengths.mean(),
            "token_count": counts.total(),
            "vocabulary": len(counts),
            "frequencies": dict(counts.most_common(top)),
            "bigrams": dict(bigrams.most_common(top)),
            "trigrams": dict(trigrams.most_common(top)),
            "cooccurrence": _network(tokens, {w for w, _ in counts.most_common(min(top, 20))}),
            "sentiment": dict(Counter(tones)),
            "tfidf": {},
            "topics": [],
            "clusters": [],
        },
        docs,
        tokens,
    )
    if not counts:
        return result
    vectorizer = CountVectorizer(
        tokenizer=str.split, token_pattern=None, lowercase=False, max_features=5000
    )
    matrix = vectorizer.fit_transform(" ".join(t) for t in tokens)
    vocab = vectorizer.get_feature_names_out()
    tfidf = TfidfTransformer().fit_transform(matrix)
    result.matrix = tfidf
    weights = np.asarray(tfidf.mean(axis=0)).ravel()
    result.summary["tfidf"] = {
        str(vocab[i]): round(float(weights[i]), 6) for i in np.argsort(-weights)[:top]
    }

    active = np.flatnonzero(matrix.getnnz(axis=1))
    distinct = len({tuple(t.indices) for t in matrix[active]})
    k = min(4, distinct, max(2, int(np.sqrt(len(active) / 2))))
    if k < 2:
        return result
    with threadpool_limits(limits=1):
        groups = KMeans(n_clusters=k, random_state=config.seed, n_init=5).fit(tfidf[active])
        lda = LatentDirichletAllocation(n_components=k, max_iter=5, random_state=config.seed, n_jobs=1)
        topic_scores = lda.fit_transform(matrix[active])
    for key, labels, centers in (
        ("clusters", groups.labels_, groups.cluster_centers_),
        ("topics", topic_scores.argmax(axis=1), lda.components_),
    ):
        assignments = np.zeros(len(tokens), dtype=int)
        assignments[active] = labels + 1
        result.documents = result.documents.with_columns(pl.Series(key, assignments).replace(0, None))
        for i, center in enumerate(centers):
            words = [str(vocab[j]) for j in np.argsort(-center)[:6] if center[j] > 0]
            result.summary[key].append(
                {"number": i + 1, "documents": int((labels == i).sum()), "words": words}
            )
    return result
