"""Baseline claim classifier: TF-IDF features with logistic regression.

TF-IDF turns text into counts that favour distinctive word pieces. Character pieces cope with
Hinglish spelling, where "toota", "tuta" and "tootaa" all mean broken.
"""

from pathlib import Path

import yaml
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline, make_pipeline, make_union

from adrian.domain.models import ClaimType
from adrian.settings import ROOT

SEED_FILE = ROOT / "data" / "demo" / "claims_seed.yaml"
TEMPLATE_FILE = ROOT / "data" / "demo" / "claims_templates.yaml"


def load_seed(path: Path = SEED_FILE) -> tuple[list[str], list[str]]:
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    pairs = [(text, label) for label, texts in data.items() for text in texts]
    return [t for t, _ in pairs], [label for _, label in pairs]


def load_templates(
    path: Path = TEMPLATE_FILE, languages: tuple[str, ...] = ("en", "hinglish", "hi")
) -> tuple[list[str], list[str]]:
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    items, items_hi = data.pop("items"), data.pop("items_hi")
    texts, labels = [], []
    for label, by_language in data.items():
        for language, patterns in by_language.items():
            if language not in languages:
                continue
            nouns = items_hi if language == "hi" else items
            for i, pattern in enumerate(patterns):
                # A few nouns per pattern: enough to vary the item without drowning real text.
                for step in range(3):
                    texts.append(pattern.format(item=nouns[(i * 3 + step) % len(nouns)]))
                    labels.append(label)
    return texts, labels


def build_model() -> Pipeline:
    features = make_union(
        TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), sublinear_tf=True),
        TfidfVectorizer(token_pattern=r"[^\W\d_]+", ngram_range=(1, 2), sublinear_tf=True),  # noqa: S106
    )
    return make_pipeline(features, LogisticRegression(alpha=1 / 30, max_iter=2000))


class TfidfClassifier:
    def __init__(self):
        texts, labels = load_seed()
        more_texts, more_labels = load_templates()
        self._model = build_model().fit(texts + more_texts, labels + more_labels)

    def predict(self, text: str) -> tuple[ClaimType, float]:
        if not text.strip():
            return ClaimType.OTHER, 0.0
        scores = self._model.predict_proba([text])[0]
        best = scores.argmax()
        return ClaimType(self._model.classes_[best]), float(scores[best])
