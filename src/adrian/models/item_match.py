"""Does the customer's photo show the item in the shop's catalogue photo?

CLIP turns each photo into 512 numbers, and similar photos get similar numbers. A small trained
layer then stretches the differences that matter between products and shrinks the rest, such as
background and lighting. The last step turns the similarity into a score from 0 to 1.
"""

from pathlib import Path

import numpy as np

from adrian.settings import ROOT

MODEL_FILE = ROOT / "models" / "item_match.npz"


class ItemMatcher:
    def __init__(self, path: Path = MODEL_FILE):
        saved = np.load(path)
        self._layer = saved["layer"]
        self._weight, self._bias = float(saved["weight"]), float(saved["bias"])

    def similarity(self, new: np.ndarray, catalogue: np.ndarray) -> np.ndarray:
        """Row by row, for CLIP vectors of the customer's and the catalogue photos."""
        new, catalogue = (np.atleast_2d(v) @ self._layer for v in (new, catalogue))
        new, catalogue = (v / np.linalg.norm(v, axis=1, keepdims=True) for v in (new, catalogue))
        return (new * catalogue).sum(1)

    def score(self, new: np.ndarray, catalogue: np.ndarray) -> np.ndarray:
        return 1 / (1 + np.exp(-(self._weight * self.similarity(new, catalogue) + self._bias)))
