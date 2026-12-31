"""The code that approves or refuses a plan. No model can change what happens here.

A payout must pass every check. Anything that fails becomes a question or goes to a person.
Scores are tested as "not score >= limit", because a broken NaN score fails every comparison.
"""

from datetime import date

from adrian.domain.models import Action, Category, Evidence, Order, Plan, Question, Ruling
from adrian.settings import Company

PAYOUTS = {Action.REFUND, Action.REPLACE}


def days_since_delivery(order: Order, today: date) -> int | None:
    return None if order.delivered_on is None else (today - order.delivered_on).days


def window_days(order: Order, company: Company) -> int:
    """Days allowed to report damage. The exception wins, then the wording of that time."""
    w = company.windows
    if order.category is Category.PERISHABLE:
        return w.damaged_days_perishable
    if order.delivered_on and order.delivered_on <= w.earlier_until:
        return w.damaged_days_earlier
    return w.damaged_days


def outside_window(order: Order, company: Company, today: date) -> bool:
    days = days_since_delivery(order, today)
    return days is not None and days > window_days(order, company)


def _escalate(*reasons: str) -> Ruling:
    return Ruling(action=Action.ESCALATE, reasons=reasons)


def _ask(question: Question, evidence: Evidence, company: Company, reason: str) -> Ruling:
    if evidence.questions_asked >= company.conversation.max_questions:
        return _escalate("question limit reached", reason)
    return Ruling(action=Action.ASK, question=question, reasons=(reason,))


def check(
    plan: Plan,
    evidence: Evidence,
    order: Order,
    company: Company,
    today: date,
    already_compensated: bool,
) -> Ruling:
    # These go to a person whatever the plan says.
    if evidence.flags:
        return _escalate(*sorted(f.value for f in evidence.flags))
    bill = evidence.bill
    if bill and bill.total_paise is not None and not bill.matches_order:
        return _escalate("bill total differs from the order")
    if already_compensated:
        return _escalate("order already compensated")
    if plan.action is Action.ESCALATE:
        return _escalate(plan.reason or "planner asked for a person")

    if plan.action is Action.ASK:
        question = plan.question or Question.DESCRIBE
        return _ask(question, evidence, company, plan.reason or "more detail needed")

    known = {p.section_id for p in evidence.policies}
    if plan.policy_id not in known:
        return _escalate("plan cites a policy section that was not found")

    t = company.thresholds
    if evidence.speech_unclear:
        return _ask(Question.CONFIRM_SPEECH, evidence, company, "speech was unclear")
    if not evidence.claim_confidence >= t.claim_type_confidence:
        return _ask(Question.DESCRIBE, evidence, company, "claim type is unclear")

    if plan.action is Action.ANSWER:
        # Harmless, but only worth sending when the section is close to what was asked.
        hit = next(p for p in evidence.policies if p.section_id == plan.policy_id)
        if not hit.score >= company.thresholds.policy_min_score:
            return _escalate("no policy answers this")
        return Ruling(
            action=Action.ANSWER,
            policy_id=plan.policy_id,
            question=plan.question,
            reasons=("quotes the policy",),
        )

    if plan.action is Action.REFUSE:
        # Code must confirm the reason. A model's opinion alone never refuses a customer.
        if evidence.claim_type == "damaged" and outside_window(order, company, today):
            return Ruling(
                action=Action.REFUSE, policy_id=plan.policy_id, reasons=("outside report window",)
            )
        return _escalate("refusal not confirmed by a rule")

    return _check_payout(plan, evidence, order, company, today)


def _check_payout(
    plan: Plan, evidence: Evidence, order: Order, company: Company, today: date
) -> Ruling:
    t = company.thresholds
    if evidence.claim_type.value not in company.payouts.claim_types:
        return _escalate(f"no automatic payout for {evidence.claim_type.value} claims")
    if order.category not in company.payouts.categories:
        return _escalate(f"no automatic payout for {order.category.value} goods")
    days = days_since_delivery(order, today)
    if days is None or days < 0:
        return _escalate("order is not marked delivered")
    if outside_window(order, company, today):
        return _escalate("outside report window")
    if order.amount_paise > company.payouts.auto_limit_rupees * 100:
        return _escalate("above automatic limit")

    if evidence.bill and not evidence.bill.matches_order:
        return _ask(Question.CLEARER_BILL, evidence, company, "bill could not be read")
    if evidence.photo is None:
        return _ask(Question.PHOTO, evidence, company, "no photo")
    if not evidence.photo.usable:
        return _ask(Question.CLEARER_PHOTO, evidence, company, "photo is not clear enough")
    if not evidence.photo.item_match_score >= t.item_match_score:
        return _ask(Question.CLEARER_PHOTO, evidence, company, "photo may not show this item")
    if not evidence.photo.damage_score >= t.damage_score:
        return _ask(Question.CLEARER_PHOTO, evidence, company, "damage is not visible")

    if evidence.risk is None:
        return _escalate("risk was not checked")
    # Checked last: an unclear photo raises the score, and deserves a question first.
    if not evidence.risk.score < t.risk_score:
        return _escalate("claim needs a closer look")
    if evidence.preference is None:
        return _ask(Question.REFUND_OR_REPLACE, evidence, company, "no stated preference")
    if evidence.preference is not plan.action:
        return _escalate("plan does not match what the customer asked for")
    if plan.action is Action.REPLACE and not order.in_stock:
        return _escalate("replacement is out of stock")
    if not company.automatic_actions:
        return _escalate("automatic actions are switched off")

    return Ruling(
        action=plan.action,
        amount_paise=order.amount_paise,
        policy_id=plan.policy_id,
        reasons=("all checks passed",),
    )
