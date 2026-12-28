"""Offline cold-start model. Training rows consist solely of column statistics."""

import math
import random
from collections.abc import Iterable, Iterator
from functools import cache

from sklearn.feature_extraction import DictVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline, make_pipeline

from .features import features

SEMANTICS = (
    "continuous",
    "discrete",
    "categorical",
    "ordinal",
    "normalized",
    "text",
    "identifier",
    "datetime",
    "time",
    "image",
    "latitude",
    "longitude",
    "currency",
    "percent",
    "url",
    "email",
    "json",
    "list",
    "mixed",
    "unknown",
    "empty",
    "boolean",
)
type Example = tuple[dict[str, float], str]


def _examples() -> Iterator[Example]:
    rng = random.Random(79)
    for n in (1, 3, 9, 27, 90):
        for _ in range(6):
            for labels in (
                ["사과", "복숭아", "참외", "포도"],
                ["R", "G", "K"],
                ["blue", "light gray", "red"],
            ):
                yield features(rng.choices(labels, k=n)), "categorical"
            yield features([f"Class{chr(65 + i)}" for i in range(min(n, 25))]), "categorical"
            yield features([f"M{rng.randrange(10**6):06}" for _ in range(n)]), "identifier"
            yield features([f"sku-{i + 300}" for i in range(n)]), "identifier"
            for words in (
                "색감이 정말 예쁘지만 크기는 작아요 다시 주문할게요".split(),
                "would certainly recommend purchasing these books next month great value".split(),
            ):
                yield (
                    features([" ".join(rng.choices(words, k=rng.randint(2, 9))) for _ in range(n)]),
                    "text",
                )
            yield features([str(rng.randint(1, 125)) for _ in range(n)]), "discrete"
            yield features([f"{rng.gauss(-2, 50):.2f}" for _ in range(n)]), "continuous"
            if n > 1:
                yield features([str(i) if i % 2 else "오류" for i in range(n)]), "mixed"


def _vector(f: dict[str, float]) -> dict[str, float]:
    # Bound unscaled length features so long documents do not dominate the other signals.
    return {
        k: math.log1p(v) if k in {"mean_length", "token_count_mean", "length_std", "entropy"} else v
        for k, v in f.items()
    }


def train_model(feedback: Iterable[Example] = ()) -> Pipeline:
    """Refit deterministically from synthetic columns plus local (features, label) pairs."""
    rows = list(_examples())
    weights = [1.0] * len(rows)
    for f, label in feedback:
        if label not in SEMANTICS or not f or not all(math.isfinite(v) and v >= 0 for v in f.values()):
            raise ValueError("학습용 특징값 또는 의미 유형이 올바르지 않습니다.")
        rows.append((f, label))
        weights.append(6.0)
    pipe = make_pipeline(DictVectorizer(sparse=True), LogisticRegression(max_iter=500, random_state=79))
    pipe.fit(
        [_vector(f) for f, _ in rows],
        [label for _, label in rows],
        logisticregression__sample_weight=weights,
    )
    return pipe


@cache
def initial_model() -> Pipeline:
    return train_model()


def probabilities(model: Pipeline | None, f: dict[str, float]) -> dict[str, float]:
    pipe = initial_model() if model is None else model
    scores = pipe.predict_proba([_vector(f)])[0]
    return {str(label): float(p) for label, p in sorted(zip(pipe.classes_, scores), key=lambda x: -x[1])}
