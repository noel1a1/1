"""Sentiment against labels given by people, on REAL sentences (DynaSent, mostly reviews).

    uv run --env-file .env python -m evaluation.sentiment dev     # choose the cut-off
    uv run --env-file .env python -m evaluation.sentiment test    # report once, never tune

The cut-off rule was fixed before any score was seen: the lowest step of 0.05 at which at least
80% of the sentences called upset are truly negative.
"""

import sys

import numpy as np
from scipy.stats import binomtest
from sklearn.metrics import cohen_kappa_score, confusion_matrix, f1_score

from adrian.datasets.claims import Split
from adrian.datasets.synthetic import load_eval
from adrian.metrics import interval
from adrian.models.claim_type import build_model
from adrian.models.fine_tuned import SENTIMENTS, FineTunedSentiment
from adrian.settings import load_company, models_dir
from training.train_sentiment import sample, sentiment_data

REALLY_UPSET = 0.80
part = sys.argv[1]
if part not in ("dev", "test"):
    sys.exit("say dev or test")
data = sentiment_data()
texts, labels = zip(*data[part], strict=True)
truth = np.array([SENTIMENTS.index(label) for label in labels])
model = FineTunedSentiment(models_dir() / "sentiment" / "seed-0")


def scores(items):
    return np.vstack(
        [model.scores(list(items[i : i + 64])).numpy() for i in range(0, len(items), 64)]
    )


table = scores(texts)
baseline = build_model().fit(*zip(*sample(data["train"]), strict=True))
simple = np.array([SENTIMENTS.index(label) for label in baseline.predict(texts)])
print(f"REAL, DynaSent {part}, n={len(truth)}")
guesses = {"TF-IDF baseline": simple, "DistilBERT": table.argmax(1)}


def macro(guess, rows):
    return f1_score(truth[rows], guess[rows], average="macro")


for name, guess in guesses.items():
    low, high = interval(lambda i, g=guess: macro(g, i), len(truth), rounds=500)
    score = macro(guess, np.arange(len(truth)))
    kappa = cohen_kappa_score(truth, guess)
    print(f"{name:16} macro F1 {score:.2f} (95% {low:.2f} to {high:.2f}), kappa {kappa:.2f}")
print(SENTIMENTS)
print(confusion_matrix(truth, guesses["DistilBERT"]))


def upset(at):
    called = table[:, 0] >= at
    if not called.any():
        return 0.0
    right = int((truth[called] == 0).sum())
    low, high = binomtest(right, int(called.sum())).proportion_ci()
    found = right / (truth == 0).sum()
    print(f"cut-off {at:.2f}: called upset {called.sum()}, truly negative ", end="")
    print(f"{right / called.sum():.0%} (95% {low:.0%} to {high:.0%}), finds {found:.0%} of them")
    return right / called.sum()


if part == "test":
    upset(load_company().queue.upset_score)
else:
    steps = [round(float(at), 2) for at in np.arange(0.30, 0.96, 0.05)]
    good = [at for at in steps if upset(at) >= REALLY_UPSET]
    print("rule picks:", good[0] if good else "no cut-off")
    claims = [r.text for r in load_eval() if r.split is Split.SYNTHETIC_VALIDATION]
    mood = scores(claims)[:, 0]
    print(f"\nSYNTHETIC validation claims, n={len(claims)}: how many would count as upset?")
    for at in (0.5, *good[:1], 0.9):
        print(f"  cut-off {at:.2f}: {(mood >= at).mean():.0%}")
    order = np.argsort(mood)
    for i in (*order[-6:][::-1], *order[:6]):
        print(f"  {mood[i]:.2f} {claims[i]}")
