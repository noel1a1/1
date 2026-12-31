"""Finds policy sections by keyword overlap (TF-IDF). Phase 4 adds dense and hybrid search."""

from datetime import date
from pathlib import Path

import yaml
from sklearn.feature_extraction.text import TfidfVectorizer

from adrian.domain.models import ClaimType, PolicyHit
from adrian.knowledge.library import load_sections
from adrian.settings import ROOT

# Policies are in English, so a Hinglish complaint is searched by its detected claim type too.
_TOPIC = {
    ClaimType.DAMAGED: "damaged items broken",
    ClaimType.WRONG: "wrong item received",
    ClaimType.DEFECTIVE: "defective items does not work",
    ClaimType.MISSING: "missing items never arrived",
    ClaimType.OVERCHARGED: "overcharged orders charged",
    ClaimType.OTHER: "",
}


class PolicySearch:
    def __init__(self, min_score: float, path: Path | None = None, on: date | None = None):
        path = path or ROOT / "config" / "policies" / "demokart_v1.yaml"
        # Version 1 has one version for the whole file, later files one per section.
        self.version = yaml.safe_load(path.read_text(encoding="utf-8")).get("version")
        self._sections = load_sections(path, on or date.today())
        self._min = min_score
        self._vectors = TfidfVectorizer(stop_words="english", sublinear_tf=True)
        self._matrix = self._vectors.fit_transform(
            f"{s.title} {s.title} {s.text}" for s in self._sections
        )

    def search(self, claim_type: ClaimType, text: str, limit: int = 3) -> tuple[PolicyHit, ...]:
        query = self._vectors.transform([f"{_TOPIC[claim_type]} {_TOPIC[claim_type]} {text}"])
        scores = (self._matrix @ query.T).toarray().ravel()
        best = scores.argsort()[::-1][:limit]
        return tuple(
            PolicyHit(
                section_id=self._sections[i].id,
                title=self._sections[i].title,
                text=self._sections[i].text,
                score=min(float(scores[i]), 1.0),
                version=self.version or self._sections[i].version,
            )
            for i in best
            if scores[i] >= self._min
        )
