"""Checks the synthetic labels against a person who has not seen them.

First run: writes data/synthetic/label_check.csv with 100 random test claims and no labels.
Fill in the `label` column (docs/collection/LABELLING.md), then run it again.
"""

import csv
import random

from sklearn.metrics import cohen_kappa_score

from adrian.datasets.claims import Split
from adrian.datasets.synthetic import EVAL_FILE, load_eval
from adrian.domain.models import ClaimType

SHEET = EVAL_FILE.with_name("label_check.csv")
claims = [r for r in load_eval() if r.split is Split.SYNTHETIC_TEST]

if not SHEET.exists():
    sample = random.Random(0).sample(claims, 100)  # noqa: S311 - a sample, not a secret
    with SHEET.open("w", encoding="utf-8-sig", newline="") as handle:  # Excel needs the mark
        writer = csv.writer(handle)
        writer.writerow(["claim", "label"])
        writer.writerows([record.text, ""] for record in sample)
    print(f"Fill in the label column of {SHEET}, using: {', '.join(ClaimType)}")
else:
    with SHEET.open(encoding="utf-8-sig", newline="") as handle:
        rows = [(r["claim"], r["label"].strip().lower()) for r in csv.DictReader(handle)]
    given = {text: label for text, label in rows if label}
    if unknown := {label for label in given.values() if label not in set(ClaimType)}:
        raise SystemExit(f"Not a label: {unknown}")
    pairs = [(r, given[r.text]) for r in claims if r.text in given]
    if not pairs:
        raise SystemExit("No labels filled in yet.")
    kappa = cohen_kappa_score([str(r.label) for r, _ in pairs], [label for _, label in pairs])
    same = sum(r.label == label for r, label in pairs)
    print(f"{len(pairs)} claims labelled, {same} the same, Cohen's kappa {kappa:.2f}")
    for record, label in pairs:
        if record.label != label:
            print(f"  {record.claim_id}: generated as {record.label}, you said {label}")
            print(f"    {record.text}")
