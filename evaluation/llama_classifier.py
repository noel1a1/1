"""Local Llama as a claim classifier with no training. SYNTHETIC validation claims only."""

import statistics
import time

import numpy as np
from sklearn.metrics import confusion_matrix, f1_score

from adrian.datasets.claims import Split
from adrian.datasets.synthetic import load_eval
from adrian.metrics import interval
from training.generate_claims import judge

held = [r for r in load_eval() if r.split is Split.SYNTHETIC_VALIDATION]
judge("warm up")
said, seconds = [], []
for record in held:
    start = time.perf_counter()
    said.append(str(judge(record.text) or "no answer"))
    seconds.append(time.perf_counter() - start)
truth, guess = np.array([str(r.label) for r in held]), np.array(said)
classes = sorted(set(truth))


def macro(rows):
    return f1_score(truth[rows], guess[rows], average="macro", labels=classes, zero_division=0)


low, high = interval(macro, len(held))
print(f"SYNTHETIC validation, n={len(held)}: macro F1 {macro(np.arange(len(held))):.2f}", end=" ")
print(f"(95% {low:.2f} to {high:.2f}), median {statistics.median(seconds):.2f}s a claim")
print(classes)
print(confusion_matrix(truth, guess, labels=classes))
