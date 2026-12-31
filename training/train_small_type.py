"""Trains the small claim classifier on the same SYNTHETIC claims as DistilBERT.

Run: uv run --env-file .env python -m training.train_small_type        (under a minute)
     uv run --env-file .env python -m training.train_small_type test   (score it once)
"""

import sys

import numpy as np
from scipy.stats import binomtest
from sklearn.metrics import f1_score

from adrian.datasets.claims import Split
from adrian.datasets.synthetic import load_eval
from adrian.knowledge.meaning import Embedder
from adrian.models.learned_type import TYPES, fit
from adrian.models.small_type import MODEL_FILE, SmallClassifier
from adrian.settings import load_company
from evaluation.llama_answers import llama_answers
from training.track import track
from training.train_claim_type import training_claims


def measure(embedder, split, name) -> dict[str, float]:
    rows = [r for r in load_eval() if r.split is split]
    truth = np.array([str(r.label) for r in rows])
    model = SmallClassifier(embedder)
    said = [model.predict(r.text) for r in rows]
    guess, sure = np.array([str(k) for k, _ in said]), np.array([s for _, s in said])
    f1 = f1_score(truth, guess, average="macro", labels=TYPES)
    print(f"SYNTHETIC {name}, n={len(rows)}: macro F1 {f1:.2f}")
    counted = sure >= load_company().thresholds.claim_type_confidence
    both = counted & (guess == llama_answers(name, [r.text for r in rows]))
    found = {"macro_f1": float(f1)}
    for what, chosen in (("alone", counted), ("with Llama agreeing", both)):
        right = int((guess == truth)[chosen].sum())
        low, high = binomtest(right, int(chosen.sum())).proportion_ci()
        print(
            f"  sure {what}: {chosen.sum()}, right {right} = {right / chosen.sum():.0%}"
            f" (95% {low:.0%} to {high:.0%})"
        )
        found[f"sure_{what.split()[0]}"] = float(chosen.mean())
        found[f"right_{what.split()[0]}"] = right / float(chosen.sum())
    return found


def main() -> None:
    embedder = Embedder()
    if sys.argv[1:] == ["test"]:
        measure(embedder, Split.SYNTHETIC_TEST, "test")
        return
    texts, labels = zip(*training_claims(), strict=True)
    vectors = np.stack([embedder.question(t) for t in texts])
    np.savez(MODEL_FILE, table=fit(vectors, labels).astype(np.float32))
    print(f"trained on {len(texts)} SYNTHETIC claims, {MODEL_FILE.stat().st_size // 1000} KB")
    track(
        "Llama-small-claim-type",
        {"rows": len(texts), "alpha": 0.1, "data": "SYNTHETIC"},
        measure(embedder, Split.SYNTHETIC_VALIDATION, "validation"),
        MODEL_FILE,
    )


if __name__ == "__main__":
    main()
