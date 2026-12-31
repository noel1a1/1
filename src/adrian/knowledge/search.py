"""Finds the policy sections for a claim, by meaning.

Code always includes the section that governs the claim, so a poor search can never hide it. The
search then adds up to three more. Only wordings that applied on the day of delivery are used.
"""

from collections.abc import Sequence
from datetime import date
from pathlib import Path
from typing import Protocol

import numpy as np

from adrian.domain.models import Category, ClaimType, Order, PolicyHit
from adrian.knowledge.library import Section, load_sections
from adrian.settings import ROOT

POLICIES = ROOT / "config" / "policies" / "demokart_v2.yaml"
_GOVERNING = {
    ClaimType.DAMAGED: ("DMG-1", "DMG-3"),
    ClaimType.WRONG: ("WRG-1",),
    ClaimType.DEFECTIVE: ("DEF-1",),
    ClaimType.MISSING: ("MIS-1", "MIS-2"),
    ClaimType.OVERCHARGED: ("OVR-1",),
    ClaimType.OTHER: (),
}
_EXCEPTIONS = {
    (ClaimType.DAMAGED, Category.PERISHABLE): ("DMG-5", "DMG-3"),
    (ClaimType.DAMAGED, Category.FURNITURE): ("DMG-7", "DMG-3"),
}


class TextEmbedder(Protocol):
    def policies(self, texts: Sequence[str]) -> np.ndarray: ...

    def question(self, text: str) -> np.ndarray: ...


class PolicySearch:
    def __init__(self, min_score: float, embedder: TextEmbedder, path: Path = POLICIES):
        self._min, self._embedder = min_score, embedder
        self._sections = load_sections(path)
        self._known = embedder.policies([f"{s.title}. {s.text}" for s in self._sections])

    def search(
        self, claim_type: ClaimType, text: str, order: Order, limit: int = 3
    ) -> tuple[PolicyHit, ...]:
        """The governing sections first, then the closest others."""
        scores = self._known @ self._embedder.question(text)
        if not np.isfinite(scores).all():
            raise ValueError("policy search gave no usable scores")
        on = order.delivered_on or date.today()
        live = [i for i, s in enumerate(self._sections) if s.starts <= on <= s.ends]
        first = _EXCEPTIONS.get((claim_type, order.category), _GOVERNING[claim_type])
        main = [i for name in first for i in live if self._sections[i].id == name]
        others = [i for i in sorted(live, key=lambda i: -scores[i]) if i not in main]
        close = [i for i in others[:limit] if scores[i] >= self._min]
        return tuple(_hit(self._sections[i], float(scores[i])) for i in main + close)


def _hit(section: Section, score: float) -> PolicyHit:
    return PolicyHit(
        section_id=section.id,
        title=section.title,
        text=section.text,
        score=min(max(score, 0.0), 1.0),
        version=section.version,
    )
