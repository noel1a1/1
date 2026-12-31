"""Compares training sets for the baseline on SYNTHETIC validation claims only (never the test)."""

import numpy as np
from sklearn.metrics import f1_score

from adrian.datasets.claims import Split, load
from adrian.datasets.synthetic import EVAL_FILE, load_eval
from adrian.metrics import interval
from adrian.models.claim_type import build_model, load_seed, load_templates

seed = [*zip(*load_seed(), strict=True), *zip(*load_templates(), strict=True)]
written = load(EVAL_FILE.with_name("claims_train.jsonl"))
every = [(r.text, str(r.label)) for r in written]
agreed = [(r.text, str(r.label)) for r in written if r.label == r.second_label]
relabelled = [(r.text, str(r.second_label or r.label)) for r in written]
held = [r for r in load_eval() if r.split is Split.SYNTHETIC_VALIDATION]
truth = np.array([str(r.label) for r in held])

print(f"SYNTHETIC validation, n={len(held)}")
for name, rows in {
    "Phase 0 sentences": seed,
    "Llama, all": every,
    "Llama, both labels agree": agreed,
    "Llama, second label": relabelled,
    "Phase 0 + Llama, agree": seed + agreed,
}.items():
    texts, labels = zip(*rows, strict=True)
    guess = build_model().fit(texts, labels).predict([r.text for r in held])

    def macro(i, guess=guess):
        return f1_score(truth[i], guess[i], average="macro", labels=sorted(set(truth)))

    low, high = interval(macro, len(held))
    print(f"{name:26} n={len(rows):5}  macro F1 {macro(np.arange(len(held))):.2f}", end=" ")
    print(f"(95% {low:.2f} to {high:.2f})")
