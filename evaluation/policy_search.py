"""Which search finds the right policy section? SYNTHETIC questions, draft policies.

    uv run --env-file .env python -m evaluation.policy_search validation   # choose
    uv run --env-file .env python -m evaluation.policy_search test         # once, after choosing

Recall@3: the share of the right sections that are among the first three found. Rule fixed before
any new method was scored: the best Recall@3 on validation wins; within 0.02, the better
Recall@1; still within 0.02, the faster one.
"""

import sys
import time
from datetime import date

import numpy as np
import yaml
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer

from adrian.knowledge.library import load_sections
from adrian.knowledge.meaning import Embedder, Reranker
from adrian.settings import ROOT

POLICIES = ROOT / "config" / "policies" / "demokart_v2.yaml"
QUESTIONS = ROOT / "data" / "synthetic" / "policy_questions.yaml"
ON = date(2027, 1, 1)
CHOSEN = "dense"  # picked on validation, before the test run


def questions(part: str) -> list[dict]:
    return yaml.safe_load(QUESTIONS.read_text(encoding="utf-8"))[part]


def recall(found: list[str], right: list[str], first: int) -> float:
    return len(set(found[:first]) & set(right)) / len(right)


def interval(values: np.ndarray) -> tuple[float, float]:
    """95% bootstrap interval of the mean."""
    picks = np.random.default_rng(0).integers(0, len(values), (5000, len(values)))
    low, high = np.quantile(values[picks].mean(1), [0.025, 0.975])
    return float(low), float(high)


def bm25(texts: list[str]):
    """Keyword search that values rare words and stops long texts from winning by length."""
    count = CountVectorizer(stop_words="english").fit(texts)
    table = count.transform(texts).toarray().astype(float)
    holders = (table > 0).sum(0)
    rarity = np.log(1 + (len(texts) - holders + 0.5) / (holders + 0.5))
    size = table.sum(1, keepdims=True)
    weight = rarity * table * 2.5 / (table + 1.5 * (0.25 + 0.75 * size / size.mean()))
    return lambda q: weight @ count.transform([q]).toarray()[0]


def fuse(*scores: np.ndarray) -> np.ndarray:
    """Reciprocal rank fusion: adds up 1 / (60 + place), so different scales do not matter.

    A score of 0 means no shared words, which earns nothing whatever its place.
    """
    return sum((s != 0) / (60 + (-s).argsort().argsort()) for s in scores)


def main() -> None:
    part = sys.argv[1]
    if part not in ("validation", "test"):
        sys.exit("say validation or test")
    if not CHOSEN:
        sys.exit("choose a method on validation first")
    sections = load_sections(POLICIES, ON)
    ids = [s.id for s in sections]
    texts = [f"{s.title}. {s.text}" for s in sections]
    embedder, reranker = Embedder(), Reranker()
    known = embedder.policies(texts)
    tfidf = TfidfVectorizer(stop_words="english", sublinear_tf=True)
    table = tfidf.fit_transform(f"{s.title} {s.title} {s.text}" for s in sections)

    def keyword(q):
        return (table @ tfidf.transform([q]).T).toarray().ravel()

    def dense(q):
        return known @ embedder.question(q)

    def reranked(first, size=10):
        def score(q):
            start = first(q)
            top = np.argsort(-start)[:size]
            result = start / 1000 - 1  # the rest stay below everything reranked
            result[top] = reranker.scores(q, [texts[i] for i in top])
            return result

        return score

    words = bm25(texts)
    methods = {
        "keyword (TF-IDF, the app)": keyword,
        "keyword (BM25)": words,
        "dense": dense,
        "hybrid (BM25 + dense)": lambda q: fuse(words(q), dense(q)),
        "dense, reranked": reranked(dense),
        "hybrid, reranked": reranked(lambda q: fuse(words(q), dense(q))),
        "dense + reranker, fused": lambda q: fuse(dense(q), reranker.scores(q, texts)),
    }
    rows = questions(part)
    covered = [r for r in rows if r["sections"]]
    outside = [r["question"] for r in rows if not r["sections"]]
    print(f"SYNTHETIC questions, {part}: {len(covered)} covered, {len(outside)} not")
    for name, method in methods.items():
        start = time.perf_counter()
        scores = [method(r["question"]) for r in covered]
        ms = (time.perf_counter() - start) / len(covered) * 1000
        found = [[ids[i] for i in np.argsort(-s)] for s in scores]
        line = f"{name:27}"
        for first in (1, 3):
            values = np.array(
                [recall(f, r["sections"], first) for f, r in zip(found, covered, strict=True)]
            )
            low, high = interval(values)
            line += f" R@{first} {values.mean():.2f} ({low:.2f} to {high:.2f})"
        print(f"{line} {ms:.0f} ms")
        if name == "dense":
            print("   top score, covered:", np.quantile([s.max() for s in scores], [0, 0.1, 0.5]))
            print("   top score, not covered:", sorted(float(dense(q).max()) for q in outside))
        if part == "validation" and "TF-IDF" not in name:
            for f, r in zip(found, covered, strict=True):
                if not set(r["sections"]) & set(f[:3]):
                    print(f"    missed {r['sections']}: {r['question']} -> {f[:3]}")


if __name__ == "__main__":
    main()
