"""Final claim-type scores on the SYNTHETIC test claims. For reporting only: never tune on them.

Run: uv run --env-file .env python -m evaluation.claim_test

Fixed on validation before this was first run: DistilBERT seed 0, the 0.60 threshold, and the
rule that a claim type counts as sure only when DistilBERT and Llama agree.
"""

import numpy as np
from sklearn.metrics import confusion_matrix, f1_score

from adrian.datasets.claims import English, Split
from adrian.datasets.synthetic import load_eval
from adrian.metrics import interval
from adrian.models.claim_type import TfidfClassifier, build_model
from adrian.models.fine_tuned import LABELS, FineTunedClassifier
from adrian.settings import load_company, models_dir
from evaluation.llama_answers import llama_answers
from training.train_claim_type import training_claims

SEED = 0
limit = load_company().thresholds.claim_type_confidence
test = [r for r in load_eval() if r.split is Split.SYNTHETIC_TEST]
texts, truth = [r.text for r in test], np.array([str(r.label) for r in test])
english = np.array([str(r.english) for r in test])
everyone = np.arange(len(test))


def macro(guess, rows):
    return f1_score(truth[rows], guess[rows], average="macro", labels=LABELS, zero_division=0)


def share(rows, chosen, good):
    """Of the chosen claims in this redraw, the share that are good."""
    picked = rows[chosen[rows]]
    return good[picked].mean() if len(picked) else np.nan


def fine_tuned(seed):
    model = FineTunedClassifier(models_dir() / "claim-type" / f"seed-{seed}")
    table = np.vstack([model.scores(texts[i : i + 32]).numpy() for i in range(0, len(texts), 32)])
    return np.array(LABELS)[table.argmax(1)], table.max(1)


first = TfidfClassifier()
said = [first.predict(text) for text in texts]
phase0, phase0_sure = np.array([str(k) for k, _ in said]), np.array([c for _, c in said])
training, labels = zip(*training_claims(), strict=True)
retrained = build_model().fit(training, labels).predict(texts)
seeds = {seed: fine_tuned(seed) for seed in range(3)}
bert, sure = seeds[SEED]
llama = llama_answers("test", texts)

print(f"SYNTHETIC test, n={len(test)}")
for name, guess in {
    "Phase 0 baseline": phase0,
    "Baseline, new claims": retrained,
    **{f"DistilBERT seed {s}": g for s, (g, _) in seeds.items()},
    "Llama 3.2 3B": llama,
}.items():
    print(f"{name:21}", end="")
    for group in ("all", *English):
        rows = everyone if group == "all" else np.flatnonzero(english == str(group))
        low, high = interval(lambda i, g=guess, r=rows: macro(g, r[i]), len(rows))
        print(f"  {group!s} {macro(guess, rows):.2f} ({low:.2f}-{high:.2f})", end="")
    print()
each = [macro(g, everyone) for g, _ in seeds.values()]
print(f"DistilBERT over 3 seeds: mean {np.mean(each):.2f}, spread {np.std(each, ddof=1):.2f}")
for name, other in {"new baseline": retrained, "Llama": llama}.items():
    low, high = interval(lambda i, o=other: macro(bert, i) - macro(o, i), len(test))
    gap = macro(bert, everyone) - macro(other, everyone)
    print(f"DistilBERT seed {SEED} minus {name}: {gap:+.2f} (95% {low:+.2f} to {high:+.2f})")

print(f"\nWhen ADRIAN would be sure (threshold {limit})")
for name, guess, counted in (
    ("Phase 0 baseline", phase0, phase0_sure >= limit),
    ("DistilBERT alone", bert, sure >= limit),
    ("DistilBERT and Llama agree", bert, (sure >= limit) & (bert == llama)),
):
    for what, chosen in (("sure", counted), ("sure, damaged", counted & (guess == "damaged"))):
        good = guess == truth
        low, high = interval(lambda i, c=chosen, g=good: share(i, c, g), len(test))
        print(f"{name:27} {what:14} {chosen.sum():3} right {good[chosen].sum():3}", end="")
        print(f" = {good[chosen].mean():.0%} (95% {low:.0%} to {high:.0%})")
wrong = (sure >= limit) & (bert == llama) & (bert == "damaged") & (truth != "damaged")
for i in np.flatnonzero(wrong):
    print(f"  wrongly sure it is damaged: [{truth[i]}] {texts[i]}")
print("\nDistilBERT, rows are the truth:", LABELS)
print(confusion_matrix(truth, bert, labels=LABELS))
