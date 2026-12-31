"""The order in which people see waiting claims. It never touches what a customer is owed (rule 5).

Safety comes first, then legal, then claims that have waited too long, then upset customers.
Waiting time outranks sentiment so that a calm customer is not left behind.
"""

from datetime import datetime, timedelta

from adrian.domain.models import Flag


def queue_order(case: dict, now: datetime, overdue_hours: float, upset: float) -> tuple:
    """Sort key: smaller is seen sooner. A claim with no sentiment score counts as calm."""
    created = datetime.fromisoformat(case["created_at"])
    if Flag.SAFETY in case["flags"]:
        group = 0
    elif Flag.LEGAL in case["flags"]:
        group = 1
    elif now - created >= timedelta(hours=overdue_hours):
        group = 2
    elif (case["negativity"] or 0.0) >= upset:
        group = 3
    else:
        group = 4
    return group, created


REASONS = ("safety", "legal", "waiting too long", "upset customer", "in turn")
