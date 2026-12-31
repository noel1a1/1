"""Policy simulator: how would recorded claims have been decided under different rules?

It replays the audit log through the real checker. Nothing is changed, sent or paid. It cannot
know what customers would have answered to a different question.
"""

from collections import Counter
from datetime import date

from pydantic import BaseModel, ConfigDict, Field

from adrian.agent.planner import plan_by_code
from adrian.agent.records import evidence_from_audit, last_decision
from adrian.domain.models import Action, Level, Order, Plan
from adrian.rules.checker import check
from adrian.service.office import Office
from adrian.settings import Company


class Changes(BaseModel):
    """The rules a manager may try out. Anything left empty stays as it is."""

    model_config = ConfigDict(extra="forbid")
    auto_limit_rupees: int | None = Field(default=None, ge=0, le=100_000)
    damaged_days: int | None = Field(default=None, gt=0, le=90)
    damage_score: float | None = Field(default=None, gt=0, le=1)
    item_match_score: float | None = Field(default=None, gt=0, le=1)
    risk_score: float | None = Field(default=None, gt=0, le=1)
    max_questions: int | None = Field(default=None, ge=0, le=5)


_WHERE = {
    "auto_limit_rupees": "payouts",
    "damaged_days": "windows",
    "max_questions": "conversation",
}


def changed_company(company: Company, changes: Changes) -> Company:
    data = company.model_dump()
    for name, value in changes.model_dump(exclude_none=True).items():
        data[_WHERE.get(name, "thresholds")][name] = value
    return Company.model_validate(data)


def replay(decision: dict, company: Company):
    order, day = Order.model_validate(decision["order"]), date.fromisoformat(decision["today"])
    evidence = evidence_from_audit(decision["evidence"])
    recorded = Plan.model_validate(decision["plan"])
    plan = plan_by_code(evidence, order, company, day) or recorded
    # Judged at the top level, so the answer shows the rules and not the current level.
    return check(plan, evidence, order, company, day, decision["paid_before"], Level.FULL)


def simulate(office: Office, changes: Changes) -> dict:
    new_company = changed_company(office.company, changes)
    before, after, moved = Counter(), Counter(), []
    paid = {"before": 0, "after": 0}
    for case in office.store.list_cases():
        decision = last_decision(office.store.read_audit(case["case_id"]))
        if decision is None:
            continue
        old, new = replay(decision, office.company), replay(decision, new_company)
        before[old.action.value] += 1
        after[new.action.value] += 1
        for when, ruling in (("before", old), ("after", new)):
            if ruling.action in (Action.REFUND, Action.REPLACE):
                paid[when] += ruling.amount_paise
        if old.action is not new.action:
            moved.append(
                {
                    "case_id": case["case_id"],
                    "before": old.action.value,
                    "after": new.action.value,
                    "why": ", ".join(new.reasons),
                }
            )
    return {
        "claims": before.total(),
        "before": before,
        "after": after,
        "automatic_paise": paid,
        "moved": moved,
    }
