"""Claim classifier: DistilBERT, a small language model, fine-tuned on ADRIAN's claim types.

It starts from weights that already know English; training only adjusts them to our six labels.
"""

from pathlib import Path

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from adrian.domain.models import ClaimType

MAX_TOKENS = 128
LABELS = tuple(str(kind) for kind in ClaimType)


class FineTunedClassifier:
    def __init__(self, folder: Path):
        # Local files only: the app never fetches a model by itself.
        self._tokens = AutoTokenizer.from_pretrained(folder, local_files_only=True)
        self._model = AutoModelForSequenceClassification.from_pretrained(
            folder, local_files_only=True, use_safetensors=True
        ).eval()
        self._labels = [ClaimType(self._model.config.id2label[i]) for i in range(len(LABELS))]

    @torch.inference_mode()
    def scores(self, texts: list[str]) -> torch.Tensor:
        """One row of probabilities per text, in the order of LABELS."""
        batch = self._tokens(
            texts, truncation=True, max_length=MAX_TOKENS, padding=True, return_tensors="pt"
        )
        return self._model(**batch).logits.softmax(-1)

    def predict(self, text: str) -> tuple[ClaimType, float]:
        if not text.strip():
            return ClaimType.OTHER, 0.0
        row = self.scores([text])[0]
        best = int(row.argmax())
        return self._labels[best], min(float(row[best]), 1.0)
