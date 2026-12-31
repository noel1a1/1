"""Learns claim types from cases that people confirmed (rule 9).

It has one job: when DistilBERT and Llama disagree, it may side with one of them. It cannot name
a third answer, and nothing it says skips the rule checker.

A new version must pass a fixed exam that customers and reviewers cannot influence. A manager
then puts it to use, and can go back to any earlier version.
"""

import io
import json
from collections import Counter
from collections.abc import Sequence

import numpy as np
import sqlalchemy as sa

from adrian.domain.models import ClaimType
from adrian.knowledge.search import TextEmbedder
from adrian.settings import ROOT, Company
from adrian.storage.control import SYSTEM
from adrian.storage.store import Store, now
from adrian.storage.tables import learned, lessons, reviews

TYPES = [str(t) for t in ClaimType]
EXAM_FILE = ROOT / "data" / "synthetic" / "claims_train.jsonl"
EXAM_PER_TYPE = 50


def fit(vectors: np.ndarray, labels: Sequence[str]) -> np.ndarray:
    """One row of weights per claim type, the last column being the starting point."""
    from sklearn.linear_model import LogisticRegression

    model = LogisticRegression(alpha=0.1, max_iter=2000).fit(vectors, labels)
    table = np.full((len(TYPES), vectors.shape[1] + 1), 0.0)
    table[:, -1] = -1e9  # a type nobody confirmed yet can never win
    for name, weights, start in zip(model.classes_, model.coef_, model.intercept_, strict=True):
        table[TYPES.index(name)] = np.append(weights, start)
    return table


def scores(table: np.ndarray, vectors: np.ndarray) -> np.ndarray:
    raw = vectors @ table[:, :-1].T + table[:, -1]
    raw = np.exp(raw - raw.max(axis=-1, keepdims=True))
    return raw / raw.sum(axis=-1, keepdims=True)


def exam_claims() -> list[tuple[str, str]]:
    """The first claims of each type on which both labels agree. Lessons never come from here."""
    count, chosen = Counter(), []
    for line in EXAM_FILE.read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        if row["label"] == row["second_label"] and count[row["label"]] < EXAM_PER_TYPE:
            count[row["label"]] += 1
            chosen.append((row["text"], row["label"]))
    return chosen


def _pack(array: np.ndarray) -> bytes:
    out = io.BytesIO()
    np.save(out, array, allow_pickle=False)
    return out.getvalue()


def _unpack(data: bytes) -> np.ndarray:
    return np.load(io.BytesIO(data), allow_pickle=False)


class Versions:
    """The trained versions of one company. Loads no models, so the web service can use it."""

    def __init__(self, store: Store):
        self._store, self._engine, self._tenant = store, store.engine, store.tenant_id

    def all(self) -> list[dict]:
        columns = [c for c in learned.c if c.name not in ("weights", "tenant_id")]
        query = sa.select(*columns).where(learned.c.tenant_id == self._tenant)
        with self._engine.connect() as db:
            rows = db.execute(query.order_by(learned.c.version.desc())).mappings()
            return [dict(r) for r in rows]

    def active(self) -> tuple[int, np.ndarray] | None:
        query = sa.select(learned).where(learned.c.tenant_id == self._tenant, learned.c.active)
        with self._engine.connect() as db:
            row = db.execute(query).mappings().first()
        return (row["version"], _unpack(row["weights"])) if row else None

    def use(self, version: int | None, by: str) -> None:
        """Switch to a version, older or newer. None turns learning off."""
        if version is not None and version not in {v["version"] for v in self.all()}:
            raise ValueError("There is no such version.")
        self._store.write_audit(SYSTEM, "learned_version", {"use": version, "by": by})
        mine = learned.c.tenant_id == self._tenant
        with self._engine.begin() as db:
            db.execute(sa.update(learned).where(mine).values(active=False))
            if version is not None:
                chosen = sa.and_(mine, learned.c.version == version)
                db.execute(sa.update(learned).where(chosen).values(active=True))

    def add(self, table: np.ndarray, count: int, exam: float) -> int:
        version = max((v["version"] for v in self.all()), default=0) + 1
        with self._engine.begin() as db:
            db.execute(
                sa.insert(learned).values(
                    tenant_id=self._tenant,
                    version=version,
                    weights=_pack(table),
                    lessons=count,
                    exam_score=exam,
                    active=False,
                    at=now(),
                )
            )
        return version


class Teacher:
    """Runs in the worker, which has the model that turns words into numbers."""

    def __init__(
        self,
        store: Store,
        company: Company,
        embedder: TextEmbedder,
        exam: Sequence[tuple[str, str]] | None = None,
    ):
        self._store, self._rules, self._embedder = store, company.learning, embedder
        self._engine, self._tenant = store.engine, store.tenant_id
        self.versions = Versions(store)
        self._exam_claims, self._exam = exam, None

    def collect(self) -> int:
        """Turn newly confirmed cases into lessons. Returns how many were added."""
        if not self._rules.allowed:
            return 0
        query = (
            sa.select(reviews)
            .outerjoin(
                lessons,
                sa.and_(
                    lessons.c.tenant_id == reviews.c.tenant_id,
                    lessons.c.case_id == reviews.c.case_id,
                ),
            )
            .where(
                reviews.c.tenant_id == self._tenant,
                reviews.c.confirmed_type.is_not(None),
                lessons.c.case_id.is_(None),
            )
        )
        with self._engine.connect() as db:
            rows = db.execute(query).mappings().all()
        added = 0
        for row in {r["case_id"]: r for r in rows}.values():
            case = self._store.case(row["case_id"])
            if not case or not case["complaint"]:
                continue  # erased, or a photo with no words
            vector = self._embedder.question(case["complaint"]).astype(np.float32)
            with self._engine.begin() as db:
                db.execute(
                    sa.insert(lessons).values(
                        tenant_id=self._tenant,
                        case_id=row["case_id"],
                        vector=_pack(vector),
                        claim_type=row["confirmed_type"],
                        by=row["by"],
                        at=now(),
                    )
                )
            added += 1
        return added

    def _chosen(self) -> list[dict]:
        """The lessons that may be used, newest first. Nobody may supply more than their share
        of them, so one reviewer alone cannot teach ADRIAN anything."""
        query = sa.select(lessons).where(lessons.c.tenant_id == self._tenant)
        with self._engine.connect() as db:
            rows = [dict(r) for r in db.execute(query.order_by(lessons.c.at.desc())).mappings()]
        total, share = Counter(r["by"] for r in rows), self._rules.max_share_per_person
        most = {
            by: n if share == 1 else int((len(rows) - n) * share / (1 - share))
            for by, n in total.items()
        }
        count, kept = Counter(), []
        for row in rows:
            count[row["by"]] += 1
            if count[row["by"]] <= most[row["by"]]:
                kept.append(row)
        return kept

    def exam_score(self, table: np.ndarray) -> float:
        if self._exam is None:
            claims = exam_claims() if self._exam_claims is None else self._exam_claims
            vectors = np.stack([self._embedder.question(text) for text, _ in claims])
            self._exam = vectors, np.array([label for _, label in claims])
        vectors, truth = self._exam
        return float((np.array(TYPES)[scores(table, vectors).argmax(1)] == truth).mean())

    def train(self) -> tuple[int | None, str]:
        """(version, what happened). A version that fails the exam is not kept."""
        chosen, rules = self._chosen(), self._rules
        labels = [r["claim_type"] for r in chosen]
        if len(chosen) < rules.min_lessons:
            return None, f"{len(chosen)} of {rules.min_lessons} lessons so far"
        few = [t for t, n in Counter(labels).items() if n < rules.min_per_type]
        usable = [r for r in chosen if r["claim_type"] not in few]
        if len({r["claim_type"] for r in usable}) < 2:
            return None, "not enough lessons of different types"
        known = self.versions.all()
        if known and known[0]["lessons"] == len(usable):
            return None, "nothing new to learn"
        table = fit(
            np.stack([_unpack(r["vector"]) for r in usable]), [r["claim_type"] for r in usable]
        )
        exam = self.exam_score(table)
        in_use = next((v["exam_score"] for v in known if v["active"]), 0.0)
        need = max(rules.min_exam_score, in_use - rules.max_exam_drop)
        passed = exam >= need
        told = f"exam {exam:.2f}, needs {need:.2f}"
        self._store.write_audit(
            SYSTEM, "learned_exam", {"lessons": len(usable), "passed": passed, "result": told}
        )
        if not passed:
            return None, f"failed: {told}"
        return self.versions.add(table, len(usable), exam), f"passed: {told}"


class LearnedTypes:
    """The tie-breaker that the claim classifier asks when its two models disagree."""

    def __init__(self, store: Store, company: Company, embedder: TextEmbedder):
        self._versions, self._embedder = Versions(store), embedder
        self._need = company.learning.tie_break_score

    def settle(self, text: str, first: ClaimType, second: ClaimType) -> tuple[ClaimType, float]:
        """One of the two answers with a score, or the first with 0 when it cannot tell."""
        found = self._versions.active()
        if found is None:
            return first, 0.0
        chances = scores(found[1], self._embedder.question(text))
        best = int(chances.argmax())
        kind, sure = ClaimType(TYPES[best]), float(chances[best])
        return (kind, sure) if kind in (first, second) and sure >= self._need else (first, 0.0)
