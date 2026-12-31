"""Measures the claim-type baseline on SYNTHETIC claims it was not trained on.

Validation shows how thresholds behave. The test claims are for reporting only: never tune on them.
"""

import numpy as np
from sklearn.metrics import confusion_matrix, f1_score

from adrian.datasets.claims import English, Split
from adrian.datasets.synthetic import load_eval
from adrian.models.claim_type import TfidfClassifier
from adrian.settings import load_company

limit = load_company().thresholds.claim_type_confidence
model = TfidfClassifier()
records = load_eval()
said = [model.predict(r.text) for r in records]
guess = np.array([str(label) for label, _ in said])
sure = np.array([score for _, score in said])
truth = np.array([str(r.label) for r in records])
split = np.array([str(r.split) for r in records])
english = np.array([str(r.english) for r in records])
classes = sorted(set(truth))


def interval(measure, rows, rounds=2000):
    """95% bootstrap interval: the measure on many random redraws of the same claims."""
    rng = np.random.default_rng(0)
    draws = [measure(rng.choice(rows, len(rows))) for _ in range(rounds)]
    return np.nanpercentile(draws, [2.5, 97.5])


def macro_f1(rows):
    return f1_score(truth[rows], guess[rows], labels=classes, average="macro", zero_division=0)


def damaged_precision(rows, at=limit):
    """Of the claims confidently called damaged, how many are? The rest risk a wrong payout."""
    called = rows[(guess[rows] == "damaged") & (sure[rows] >= at)]
    return (truth[called] == "damaged").mean() if len(called) else np.nan


validation = np.flatnonzero(split == Split.SYNTHETIC_VALIDATION)
print(f"SYNTHETIC validation, n={len(validation)}, macro F1 {macro_f1(validation):.2f}")
print("threshold  answered  damaged-precision")
for at in (0.4, 0.5, 0.6, 0.7, 0.8):
    answered = (sure[validation] >= at).mean()
    print(f"{at:9.2f}  {answered:8.0%}  {damaged_precision(validation, at):17.2f}")

test = np.flatnonzero(split == Split.SYNTHETIC_TEST)
print(f"\nSYNTHETIC test, threshold {limit}")
for name, rows in {
    "all": test,
    **{str(e): test[english[test] == e] for e in English},
}.items():
    low, high = interval(macro_f1, rows)
    print(f"{name:7} n={len(rows)}  macro F1 {macro_f1(rows):.2f} (95% {low:.2f} to {high:.2f})")
called = test[(guess[test] == "damaged") & (sure[test] >= limit)]
low, high = interval(damaged_precision, test)
print(f"answered {(sure[test] >= limit).mean():.0%}")
print(
    f"confidently damaged: {len(called)}, right {int((truth[called] == 'damaged').sum())} "
    f"(precision {damaged_precision(test):.2f}, 95% {low:.2f} to {high:.2f})"
)
print("\nrows are the truth:", classes)
print(confusion_matrix(truth[test], guess[test], labels=classes))
