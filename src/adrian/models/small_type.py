"""A 10 KB claim classifier that ships with the code.

It stands in when the fine-tuned DistilBERT is not on this computer, so that ADRIAN works right
after installing. It reuses the policy search's embedder. Llama must still agree with it.

Most of its training claims were written by Llama 3.2, so Meta's licence requires a name that
starts with "Llama".
"""

from pathlib import Path

import numpy as np

from adrian.domain.models import ClaimType
from adrian.knowledge.search import TextEmbedder
from adrian.models.learned_type import TYPES, scores
from adrian.settings import ROOT

MODEL_FILE = ROOT / "models" / "Llama-small-claim-type.npz"


class SmallClassifier:
    def __init__(self, embedder: TextEmbedder, path: Path = MODEL_FILE):
        with np.load(path, allow_pickle=False) as saved:
            self._table = saved["table"]
        self._embedder = embedder

    def predict(self, text: str) -> tuple[ClaimType, float]:
        chances = scores(self._table, self._embedder.question(text))
        best = int(chances.argmax())
        return ClaimType(TYPES[best]), float(chances[best])
