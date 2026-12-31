"""What the audit log keeps of a decision, and how to read it back.

The log can never be edited, so it holds no customer words. Those stay with the case, where they
can be erased. An LLM's reason may echo the customer, so it stays with the case too.
"""

from adrian.domain.models import Evidence, Plan


def evidence_for_audit(evidence: Evidence) -> dict:
    kept = evidence.model_dump(mode="json", exclude={"text", "latest"})
    for policy in kept["policies"]:
        del policy["text"]  # the policy file has it, under this version
    return kept


def plan_for_audit(plan: Plan) -> dict:
    return plan.model_dump(mode="json", exclude=None if plan.source == "code" else {"reason"})


def evidence_from_audit(kept: dict) -> Evidence:
    policies = [p | {"text": ""} for p in kept["policies"]]
    return Evidence.model_validate(kept | {"text": "", "policies": policies})


def last_decision(rows: list[dict]) -> dict | None:
    """The newest decision among a case's audit rows."""
    return next((r["detail"] for r in reversed(rows) if r["event"] == "decision"), None)
