"""Export, erasure and automatic removal of customers' data."""

from datetime import UTC, datetime, timedelta

from adrian.storage.store import Store


class OpenClaims(ValueError):
    """Data that an open claim still needs cannot be erased yet."""


def export(store: Store, customer_id: str) -> dict:
    """Everything ADRIAN keeps about a customer, except how it scores risk."""
    found = []
    for case in store.cases_of(customer_id):
        decisions = [
            {
                "at": r["at"],
                "event": r["event"],
                "outcome": r["detail"].get("ruling", {}).get("action"),
            }
            for r in store.read_audit(case["case_id"])
        ]
        talk = [
            {k: m[k] for k in ("at", "sender", "text", "attached")}
            for m in store.messages_of(case["case_id"])
        ]
        kept = {k: case[k] for k in ("case_id", "order_id", "complaint", "status", "created_at")}
        found.append(
            kept
            | {"photo_kept": bool(case["photo_hash"]), "messages": talk, "decisions": decisions}
        )
    return {"customer_id": customer_id, "cases": found}


def erase(store: Store, customer_id: str) -> int:
    """Remove a customer's words and photos. Returns how many cases were emptied."""
    cases = store.cases_of(customer_id)
    if any(c["status"] != "closed" for c in cases):
        raise OpenClaims("You still have an open claim. Your data can be erased once it is closed.")
    for case in cases:
        store.erase_case(case["case_id"])
        store.write_audit(case["case_id"], "erased", {"by": "customer"})
    return len(cases)


def remove_old(store: Store, keep_days: int, at: datetime | None = None) -> int:
    limit = ((at or datetime.now(UTC)) - timedelta(days=keep_days)).isoformat()
    old = [
        c
        for c in store.list_cases("closed")
        if c["complaint"] and c["closed_at"] and c["closed_at"] < limit
    ]
    for case in old:
        store.erase_case(case["case_id"])
        store.write_audit(case["case_id"], "erased", {"by": "keep_days"})
    return len(old)
