"""Two small models that search by meaning instead of by shared words. Both run on the CPU.

The embedder turns a text into 384 numbers, so that texts with similar meaning get similar
numbers. Each policy is read once in advance, which makes it fast. The reranker reads a question
and one policy together, which is slower but more careful, so it only sees a shortlist.
"""

from collections.abc import Sequence

import numpy as np
import torch
from transformers import AutoModel, AutoModelForSequenceClassification, AutoTokenizer

EMBEDDER = "BAAI/bge-small-en-v1.5", "5c38ec7c405ec4b44b94cc5a9bb96e735b38267a"  # MIT
RERANKER = (  # Apache 2.0
    "cross-encoder/ms-marco-MiniLM-L6-v2",
    "233902d25c440f23af6f7d6e94d2946bac0bee0a",
)
_QUESTION = "Represent this sentence for searching relevant passages: "  # as its authors advise


class Embedder:
    def __init__(self):
        name, revision = EMBEDDER
        self._tokens = AutoTokenizer.from_pretrained(name, revision=revision)
        self._model = AutoModel.from_pretrained(name, revision=revision).eval()

    @torch.inference_mode()
    def _read(self, texts: Sequence[str]) -> np.ndarray:
        batch = self._tokens(
            list(texts), padding=True, truncation=True, max_length=256, return_tensors="pt"
        )
        first = self._model(**batch).last_hidden_state[:, 0]
        return torch.nn.functional.normalize(first, dim=1).numpy()

    def policies(self, texts: Sequence[str]) -> np.ndarray:
        return self._read(texts)

    def question(self, text: str) -> np.ndarray:
        return self._read([_QUESTION + text])[0]


class Reranker:
    def __init__(self):
        name, revision = RERANKER
        self._tokens = AutoTokenizer.from_pretrained(name, revision=revision)
        self._model = AutoModelForSequenceClassification.from_pretrained(
            name, revision=revision
        ).eval()

    @torch.inference_mode()
    def scores(self, question: str, texts: Sequence[str]) -> np.ndarray:
        """0 to 1 for each text."""
        batch = self._tokens(
            [question] * len(texts),
            list(texts),
            padding=True,
            truncation=True,
            max_length=384,
            return_tensors="pt",
        )
        return self._model(**batch).logits[:, 0].sigmoid().numpy()
