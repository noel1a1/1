"""Does learning from confirmed claim types help, and what does false feedback do? SYNTHETIC.

Run: uv run --env-file .env python -m evaluation.learning validation   (choose here)
     uv run --env-file .env python -m evaluation.learning test         (report once)

Lessons are the synthetic validation claims with their true type, as if people had confirmed them.
"validation" teaches four fifths of them and scores the rest, in turn. "test" teaches all of them.
False feedback replaces a share of the types with a random other one.
"""

import sys

import numpy as np
from scipy.stats import binomtest
from sklearn.model_selection import StratifiedKFold

from adrian.datasets.claims import Split
from adrian.datasets.synthetic import load_eval
from adrian.knowledge.meaning import Embedder
from adrian.models.fine_tuned import LABELS, FineTunedClassifier
from adrian.models.learned_type import TYPES, exam_claims, fit, scores
from adrian.settings import load_company, models_dir
from evaluation.llama_answers import llama_answers

REPEATS = 20
company = load_company()
rules, limit = company.learning, company.thresholds.claim_type_confidence
which = sys.argv[1]
rng = np.random.default_rng(0)
embedder = Embedder()


def read(split, name):
    rows = [r for r in load_eval() if r.split is split]
    texts = [r.text for r in rows]
    model = FineTunedClassifier(models_dir() / "claim-type" / "seed-0")
    table = np.vstack([model.scores(texts[i : i + 32]).numpy() for i in range(0, len(texts), 32)])
    return {
        "truth": np.array([str(r.label) for r in rows]),
        "vectors": np.stack([embedder.question(t) for t in texts]),
        "bert": np.array(LABELS)[table.argmax(1)],
        "sure": table.max(1) >= limit,
        "llama": llama_answers(name, texts),
    }


def settled(table, asked, need):
    """(answers, counted as sure) with the tie-breaker, as the app does it."""
    chances = scores(table, asked["vectors"])
    pick, top = np.array(TYPES)[chances.argmax(1)], chances.max(1)
    agree = asked["sure"] & (asked["bert"] == asked["llama"])
    sided = asked["sure"] & ~agree & (top >= need)
    sided &= (pick == asked["bert"]) | (pick == asked["llama"])
    return np.where(sided, pick, asked["bert"]), agree | sided, sided


def spoil(labels, share):
    wrong = labels.copy()
    for i in rng.choice(len(labels), round(share * len(labels)), replace=False):
        wrong[i] = rng.choice([t for t in TYPES if t != labels[i]])
    return wrong


def show(name, right, count, total):
    low, high = binomtest(int(right), int(count)).proportion_ci()
    print(f"{name:34} sure {count:3}/{total}  right {right:3} = {right / count:.0%}", end="")
    print(f" (95% {low:.0%} to {high:.0%})")


def exam(table):
    return (np.array(TYPES)[scores(table, exam_vectors).argmax(1)] == exam_truth).mean()


questions = exam_claims()
exam_vectors = np.stack([embedder.question(t) for t, _ in questions])
exam_truth = np.array([label for _, label in questions])
lessons = read(Split.SYNTHETIC_VALIDATION, "validation")
print(f"SYNTHETIC {which}. Lessons {len(lessons['truth'])}, exam {len(questions)}")

if which == "validation":
    asked, folds = lessons, StratifiedKFold(5, shuffle=True, random_state=0)
    before = asked["sure"] & (asked["bert"] == asked["llama"])
    total = len(asked["truth"])
    good = (asked["bert"] == asked["truth"]) & before
    show("without learning", good.sum(), before.sum(), total)
    for need in (0.3, 0.4, 0.5, 0.6, 0.7):
        answer, counted = asked["bert"].copy(), np.zeros(total, bool)
        for teach, ask in folds.split(asked["vectors"], asked["truth"]):
            table = fit(asked["vectors"][teach], asked["truth"][teach])
            part = {k: v[ask] for k, v in asked.items()}
            answer[ask], counted[ask], _ = settled(table, part, need)
        right = (answer == asked["truth"]) & counted
        show(f"with learning, score {need}", right.sum(), counted.sum(), total)
    print(f"exam score, no false feedback: {exam(fit(asked['vectors'], asked['truth'])):.2f}")
else:
    asked = read(Split.SYNTHETIC_TEST, "test")
    total, need = len(asked["truth"]), rules.tie_break_score
    before = asked["sure"] & (asked["bert"] == asked["llama"])
    show("without", ((asked["bert"] == asked["truth"]) & before).sum(), before.sum(), total)
    for share in (0, 0.1, 0.2, 0.3, 0.5):
        results = []
        for _ in range(REPEATS if share else 1):
            table = fit(lessons["vectors"], spoil(lessons["truth"], share))
            answer, counted, sided = settled(table, asked, need)
            right = answer == asked["truth"]
            results.append(
                (counted.sum(), (right & counted).sum(), sided.sum(), (right & sided).sum())
                + (exam(table),)
            )
        table = np.array(results, dtype=float)
        if not share:
            show("with learning", int(table[0, 1]), int(table[0, 0]), total)
            print(f"  settled {table[0, 2]:.0f} disagreements, {table[0, 3]:.0f} of them rightly")
        passed = table[:, 4] >= rules.min_exam_score
        mean = table.mean(0)
        print(
            f"false feedback {share:.0%}: exam {mean[4]:.2f} ({table[:, 4].min():.2f} to "
            f"{table[:, 4].max():.2f}), passed {passed.sum()}/{len(passed)}, sure {mean[0]:.0f}, "
            f"right {table[:, 1].sum() / table[:, 0].sum():.1%}, settled wrongly "
            f"{mean[2] - mean[3]:.1f} of {mean[2]:.1f}"
        )
