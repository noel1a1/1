"""Chooses the next step without an LLM: a small trained ranking over the message's meaning.

It scores each step from the 384 numbers the policy search already works out, plus what ADRIAN is
waiting for, and picks the highest.
"""

from pathlib import Path

import numpy as np

from adrian.agent.planner import next_plan, next_question
from adrian.domain.models import Evidence, Order, Plan, Question
from adrian.knowledge.search import TextEmbedder
from adrian.settings import ROOT, Company

MODEL_FILE = ROOT / "models" / "next_step.npz"
STEPS = ("ask", "quote_policy", "escalate")
WAITING = (Question.DESCRIBE.value, Question.PHOTO.value, Question.CLEARER_PHOTO.value)


def features(vector: np.ndarray, waiting_for: str) -> np.ndarray:
    return np.concatenate([vector, [float(waiting_for == w) for w in WAITING]])


class LearnedPlanner:
    source = "learned ranking"

    def __init__(self, company: Company, embedder: TextEmbedder, path: Path = MODEL_FILE):
        saved = np.load(path)
        self._weights, self._bias = saved["weights"], saved["bias"]
        self._company, self._embedder = company, embedder

    def scores(self, message: str, waiting_for: str) -> np.ndarray:
        """0 to 1 for each step, adding up to 1."""
        x = features(self._embedder.question(message), waiting_for)
        raw = self._weights @ x + self._bias
        raw = np.exp(raw - raw.max())
        return raw / raw.sum()

    def plan(self, evidence: Evidence, order: Order) -> Plan:
        question = next_question(evidence, self._company)
        scores = self.scores(evidence.latest or evidence.text, question.value)
        if not np.isfinite(scores).all():
            raise ValueError("the ranking gave no usable scores")
        best = int(scores.argmax())
        reason = f"ranked {STEPS[best]} first ({scores[best]:.0%})"
        return next_plan(STEPS[best], evidence, question, reason, self.source)
