"""Does the policy search find the right section? SYNTHETIC questions, draft policies.

    uv run python -m evaluation.policy_search validation   # choose
    uv run python -m evaluation.policy_search test         # once, after a method is chosen

Recall@3: the share of the right sections that are among the first three found.
"""

import sys
from datetime import date

import numpy as np
import yaml

from adrian.domain.models import ClaimType
from adrian.knowledge.search import PolicySearch
from adrian.settings import ROOT, load_company

POLICIES = ROOT / "config" / "policies" / "demokart_v2.yaml"
QUESTIONS = ROOT / "data" / "synthetic" / "policy_questions.yaml"
ON = date(2027, 1, 1)
CHOSEN: str | None = None  # the method picked on validation


def questions(part: str) -> list[dict]:
    return yaml.safe_load(QUESTIONS.read_text(encoding="utf-8"))[part]


def recall(found: list[str], right: list[str], first: int) -> float:
    return len(set(found[:first]) & set(right)) / len(right)


def interval(values: np.ndarray) -> tuple[float, float]:
    """95% bootstrap interval of the mean."""
    picks = np.random.default_rng(0).integers(0, len(values), (5000, len(values)))
    low, high = np.quantile(values[picks].mean(1), [0.025, 0.975])
    return float(low), float(high)


def main() -> None:
    part = sys.argv[1]
    if part not in ("validation", "test"):
        sys.exit("say validation or test")
    if part == "test" and CHOSEN is None:
        sys.exit("choose a method on validation first")
    search = PolicySearch(load_company().thresholds.policy_min_score, POLICIES, ON)
    rows = questions(part)
    covered = [r for r in rows if r["sections"]]
    # The claim type is left out, so this measures the search alone.
    found = [[h.section_id for h in search.search(ClaimType.OTHER, r["question"])] for r in covered]
    print(f"SYNTHETIC questions, {part}: {len(covered)} covered by a policy, keyword search")
    for first in (1, 3):
        values = np.array(
            [recall(f, r["sections"], first) for f, r in zip(found, covered, strict=True)]
        )
        low, high = interval(values)
        print(f"  Recall@{first} {values.mean():.2f} ({low:.2f} to {high:.2f})")
    silent = [not search.search(ClaimType.OTHER, r["question"]) for r in rows if not r["sections"]]
    print(f"  not covered by any policy: found nothing for {sum(silent)} of {len(silent)}")
    if part == "validation":
        for f, r in zip(found, covered, strict=True):
            if not set(r["sections"]) & set(f):
                print(f"    missed {r['sections']}: {r['question']} -> {f}")


if __name__ == "__main__":
    main()
