"""Cross-validates the baseline on the handwritten SYNTHETIC sentences.

Templates are only ever used for training. This is a sanity check, not a test-set result.
"""

import numpy as np
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedKFold

from adrian.models.claim_type import build_model, load_seed, load_templates

texts, labels = map(np.array, load_seed())
extra_texts, extra_labels = load_templates()
classes = np.array(sorted(set(labels)))
runs, f1s = [], []
for seed in range(5):
    scores = np.zeros((len(texts), len(classes)))
    folds = StratifiedKFold(5, shuffle=True, random_state=seed)
    for train, held_out in folds.split(texts, labels):
        model = build_model().fit([*texts[train], *extra_texts], [*labels[train], *extra_labels])
        scores[held_out] = model.predict_proba(texts[held_out])
    runs.append(scores)
    f1s.append(f1_score(labels, classes[scores.argmax(1)], average="macro"))
print(f"SYNTHETIC, n={len(texts)}, macro F1 {np.mean(f1s):.2f} over 5 shuffles")
print("threshold  damaged-precision  damaged-recall  answered")
for limit in (0.35, 0.4, 0.45, 0.5, 0.55, 0.6, 0.65, 0.7):
    right = wrong = 0
    answered = []
    for scores in runs:
        sure = scores.max(1) >= limit
        said = (classes[scores.argmax(1)] == "damaged") & sure
        right += int((labels[said] == "damaged").sum())
        wrong += int((labels[said] != "damaged").sum())
        answered.append(sure.mean())
    total = 5 * (labels == "damaged").sum()
    print(
        f"{limit:9.2f}  {right / max(right + wrong, 1):17.2f}  {right / total:14.2f}"
        f"  {np.mean(answered):8.2f}"
    )
