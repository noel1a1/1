"""Classifiers made by fine-tuning DistilBERT, a small language model.

Each starts from weights that already know English; training only adjusts them to our labels.
"""

from pathlib import Path

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from adrian.domain.models import ClaimType

MAX_TOKENS = 128
LABELS = tuple(str(kind) for kind in ClaimType)
SENTIMENTS = ("negative", "neutral", "positive")


class TextModel:
    def __init__(self, folder: Path, labels: tuple[str, ...]):
        # Local files only: the app never fetches a model by itself.
        self._tokens = AutoTokenizer.from_pretrained(folder, local_files_only=True)
        self._model = AutoModelForSequenceClassification.from_pretrained(
            folder, local_files_only=True, use_safetensors=True
        ).eval()
        found = tuple(name for _, name in sorted(self._model.config.id2label.items()))
        if found != labels:
            raise ValueError(f"model in {folder} was trained for {found}")

    @torch.inference_mode()
    def scores(self, texts: list[str]) -> torch.Tensor:
        """One row of probabilities per text, in the order of the labels."""
        batch = self._tokens(
            texts, truncation=True, max_length=MAX_TOKENS, padding=True, return_tensors="pt"
        )
        return self._model(**batch).logits.softmax(-1)


class FineTunedClassifier(TextModel):
    def __init__(self, folder: Path):
        super().__init__(folder, LABELS)

    def predict(self, text: str) -> tuple[ClaimType, float]:
        if not text.strip():
            return ClaimType.OTHER, 0.0
        row = self.scores([text])[0]
        best = int(row.argmax())
        return ClaimType(LABELS[best]), min(float(row[best]), 1.0)


class FineTunedSentiment(TextModel):
    """Used only to order the queue of claims waiting for a person (rule 5)."""

    def __init__(self, folder: Path):
        super().__init__(folder, SENTIMENTS)

    def negativity(self, text: str) -> float:
        return float(self.scores([text])[0][0]) if text.strip() else 0.0
