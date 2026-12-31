"""Earned autonomy: ADRIAN may act alone only after people have mostly agreed with it.

Level 0 Shadow:  ADRIAN collects evidence and decides in private. A person decides unaided.
Level 1 Assist:  the reviewer sees what ADRIAN would do and approves or changes it.
Level 2 Limited: small payouts are automatic.
Level 3 Full:    payouts up to the company's limit are automatic.

Moving up needs enough reviewed cases, a low wrong rate and a manager. Moving down is automatic.
"""

from scipy.stats import binomtest

from adrian.domain.models import Level
from adrian.settings import Autonomy


def wrong_range(reviewed: int, wrong: int) -> tuple[float, float]:
    """The lowest and highest wrong rate that fits the reviews (exact, 95% on each side)."""
    if not reviewed:
        return 0.0, 1.0
    low, high = binomtest(wrong, reviewed).proportion_ci(confidence_level=0.90)
    return float(low), float(high)


def why_not_up(level: Level, reviewed: int, wrong: int, rules: Autonomy) -> str | None:
    """None when a manager may move up one level, or the reason they may not."""
    if level is Level.FULL:
        return "already at the top level"
    if reviewed < rules.min_reviewed:
        return f"{reviewed} of {rules.min_reviewed} reviewed cases so far"
    _, high = wrong_range(reviewed, wrong)
    if high > rules.max_wrong_rate:
        return (
            f"the wrong rate could be {high:.0%}, and at most {rules.max_wrong_rate:.0%} is allowed"
        )
    return None


def must_drop(level: Level, reviewed: int, wrong: int, rules: Autonomy) -> bool:
    """True when the wrong rate is too high even on the kindest reading of the reviews."""
    low, _ = wrong_range(reviewed, wrong)
    return level > Level.SHADOW and low > rules.drop_wrong_rate
