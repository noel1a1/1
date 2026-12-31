"""Compares claim classifiers and picks a threshold on SYNTHETIC validation claims, never the test.

Run: uv run --env-file .env python -m evaluation.classifier_choices

The threshold rule was fixed before any score was seen: the lowest step of 0.05 at which at
least 90% of the claims ADRIAN answers are right. Below the threshold ADRIAN asks or escalates.
"""

import time

import numpy as np
from sklearn.metrics import f1_score

from adrian.datasets.claims import Split
from adrian.datasets.synthetic import load_eval
from adrian.metrics import interval
from adrian.models.claim_type import build_model
from adrian.models.fine_tuned import LABELS, FineTunedClassifier
from adrian.settings import models_dir
from evaluation.llama_answers import llama_answers
from training.train_claim_type import training_claims

RIGHT_WHEN_ANSWERED = 0.90
held = [r for r in load_eval() if r.split is Split.SYNTHETIC_VALIDATION]
texts, truth = [r.text for r in held], np.array([str(r.label) for r in held])
everyone = np.arange(len(held))


def macro(guess, rows=everyone):
    return f1_score(truth[rows], guess[rows], average="macro", labels=LABELS, zero_division=0)


def show(name, guess):
    low, high = interval(lambda rows: macro(guess, rows), len(held))
    print(f"{name:28} macro F1 {macro(guess):.2f} (95% {low:.2f} to {high:.2f})", end="")
    print(f", right {(guess == truth).sum()} of {len(held)}")


print(f"SYNTHETIC validation, n={len(held)}")
training, labels = zip(*training_claims(), strict=True)
baseline = build_model().fit(training, labels)
show(f"TF-IDF, same {len(training)} claims", baseline.predict(texts))
llama = llama_answers("validation", texts)
show("Llama 3.2 3B, no training", llama)

scores = {}
for folder in sorted((models_dir() / "claim-type").glob("seed-*")):
    model = FineTunedClassifier(folder)
    scores[folder.name] = model.scores(texts).numpy()
    model.predict(texts[0])
    start = time.perf_counter()
    for text in texts:
        model.predict(text)
    speed = (time.perf_counter() - start) / len(texts)
    show(f"DistilBERT {folder.name}", np.array(LABELS)[scores[folder.name].argmax(1)])
    print(f"{'':28} {speed * 1000:.0f} ms a claim")

guesses = {name: np.array(LABELS)[s.argmax(1)] for name, s in scores.items()}
each = [macro(g) for g in guesses.values()]
print(
    f"DistilBERT over {len(each)} seeds: "
    f"mean {np.mean(each):.2f}, spread {np.std(each, ddof=1):.2f}"
)

for name, table in scores.items():
    guess, sure = guesses[name], table.max(1)
    gap = interval(lambda rows, g=guess: macro(g, rows) - macro(llama, rows), len(held))
    print(f"\n{name}: minus Llama {macro(guess) - macro(llama):+.2f} ", end="")
    print(f"(95% {gap[0]:+.2f} to {gap[1]:+.2f}, same claims)")
    print("threshold  answered  right-when-answered  with Llama on the rest")
    chosen = None
    for at in np.arange(0.30, 0.96, 0.05):
        answered = sure >= at
        right = (guess == truth)[answered].mean() if answered.any() else np.nan
        both = np.where(answered, guess, llama)
        print(f"{at:9.2f}  {answered.mean():8.0%}  {right:19.0%}  macro F1 {macro(both):.2f}")
        if chosen is None and right >= RIGHT_WHEN_ANSWERED:
            chosen = at
    print("rule picks:", "no threshold" if chosen is None else f"{chosen:.2f}")
    print("both models agree, and DistilBERT is at least this sure")
    for at in (0.0, 0.6, 0.8):
        agreed = (guess == llama) & (sure >= at)
        right = (guess == truth)[agreed].sum()
        paid = agreed & (guess == "damaged")
        print(f"{at:9.2f}  {agreed.mean():8.0%}  right {right} of {agreed.sum()}", end="")
        print(f", damaged right {(truth[paid] == 'damaged').sum()} of {paid.sum()}")
