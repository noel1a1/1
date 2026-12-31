"""How ADRIAN is doing for one company: speed, failures, cost, and whether claims have changed.

Drift means that this week's claims differ from the four weeks before. The models were chosen on
older claims, so a change is a reason to check them again, not proof that they are wrong.
"""

import json
import math
import time
from collections import Counter

import numpy as np
from scipy.stats import chi2

from adrian.domain.models import ClaimType
from adrian.service.office import Office

DAY = 86400
RECENT, BEFORE = 7 * DAY, 28 * DAY
FAILED = "failed"


def shift(now: Counter, before: Counter, kinds: list[str]) -> tuple[float, float]:
    """(how far the mix moved, how far chance alone would move it 1 time in 100).

    The first number is the population stability index. Small samples move a lot by luck, which
    is why the second is needed.
    """
    n, m = sum(now.values()), sum(before.values())
    moved = 0.0
    for kind in kinds:
        a = (now[kind] + 0.5) / (n + 0.5 * len(kinds))
        b = (before[kind] + 0.5) / (m + 0.5 * len(kinds))
        moved += (a - b) * math.log(a / b)
    return moved, float(chi2.ppf(0.99, len(kinds) - 1)) * (1 / n + 1 / m)


def health(office: Office, at: float | None = None) -> dict:
    at, rules = at or time.time(), office.company.monitoring
    rows = office.store.runs_since(at - RECENT - BEFORE)
    recent = [r for r in rows if r["at"] >= at - RECENT]
    older = [r for r in rows if r["at"] < at - RECENT]
    if not recent:
        return {"claims": 0, "alerts": []}
    count = len(recent)
    seconds = np.array([r["seconds"] for r in recent])
    broken = Counter(name for r in recent for name in json.loads(r["failures"]))
    steps: dict[str, list[float]] = {}
    for r in recent:
        for name, took in json.loads(r["steps"]).items():
            steps.setdefault(name, []).append(took)
    failing = sum(r["action"] == FAILED or r["failures"] != "[]" for r in recent) / count
    slow = float(np.quantile(seconds, 0.95))
    waited = float(np.quantile([r["waited"] for r in recent], 0.95))

    alerts, drift = [], None
    if count >= rules.min_claims:
        if slow > rules.max_seconds:
            alerts.append(f"1 message in 20 takes over {slow:.0f} seconds to handle.")
        if waited > rules.max_wait_seconds:
            alerts.append(f"1 message in 20 waits over {waited:.0f} seconds. Add a worker.")
        if failing > rules.max_failure_share:
            alerts.append(f"Something failed on {failing:.0%} of messages.")
        if len(older) >= rules.min_claims:
            moved, luck = shift(
                Counter(r["claim_type"] for r in recent),
                Counter(r["claim_type"] for r in older),
                [str(t) for t in ClaimType],
            )
            unsure = Counter(str(r["sure"]) for r in recent), Counter(str(r["sure"]) for r in older)
            moved_sure, luck_sure = shift(*unsure, ["True", "False"])
            drift = {"claim_types": round(moved, 3), "sure": round(moved_sure, 3)}
            if moved > max(rules.max_shift, luck):
                alerts.append("The mix of claim types has changed. Check the models on new claims.")
            if moved_sure > max(rules.max_shift, luck_sure):
                alerts.append("ADRIAN is sure about a different share of claims than before.")
    return {
        "claims": count,
        "typical_seconds": round(float(np.median(seconds)), 2),
        "slow_seconds": round(slow, 2),
        "slow_wait": round(waited, 2),
        "steps": {name: round(float(np.median(took)), 3) for name, took in steps.items()},
        "failing_share": round(failing, 4),
        "failures": dict(broken.most_common()),
        "to_person_share": round(sum(r["action"] == "escalate" for r in recent) / count, 4),
        "drift": drift,
        "rupees_per_claim": round(float(seconds.mean()) / 3600 * rules.rupees_per_hour, 4),
        "alerts": alerts,
    }
