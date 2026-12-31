"""What reviewers and managers do. People's payouts pass through the same code as ADRIAN's."""

from adrian.agent.payouts import pay
from adrian.agent.queue import waiting
from adrian.agent.records import last_decision
from adrian.agent.replies import rupees
from adrian.domain.models import Action, ClaimType, Level, Order, Ruling
from adrian.rules.autonomy import must_drop, why_not_up
from adrian.service.office import Office, picked_for_check
from adrian.storage.accounts import User

# Fixed reasons, so a customer never reads an accusation (rule 14).
REFUSALS = {
    "outside_window": "it was reported after the time our policy allows",
    "not_covered": "our policy does not cover what happened",
    "not_confirmed": "we could not confirm the problem from what we received",
}


class NotAllowed(ValueError):
    """The message can be shown to staff."""


def order_of(office: Office, case: dict) -> Order:
    order = office.shop.get_order(case["customer_id"], case["order_id"])
    if order is None:
        raise NotAllowed("The store no longer has this order.")
    return order


def proposal(decision: dict | None) -> str | None:
    """What ADRIAN did, or would have done alone. None when it left the choice to a person."""
    if decision is None:
        return None
    ruling = decision["ruling"]
    done = ruling["action"] if ruling["action"] in ("refund", "replace", "refuse") else None
    return ruling.get("held") or done


def queue(office: Office) -> list[dict]:
    busy = office.jobs.busy_cases(office.company.tenant_id)
    return [
        {k: c[k] for k in ("case_id", "order_id", "customer_id", "complaint", "created_at", "why")}
        | {"busy": c["case_id"] in busy}
        for c in waiting(office.store, office.company)
    ]


def spot_checks(office: Office) -> list[dict]:
    """Automatic decisions picked for a person to check afterwards."""
    done = {r["case_id"] for r in office.control.reviews()}
    found = []
    for case in office.store.list_cases("closed"):
        case_id = case["case_id"]
        if case_id in done or not picked_for_check(case_id, office.company.autonomy.check_share):
            continue
        decided = proposal(last_decision(office.store.read_audit(case_id)))
        if decided and case["complaint"]:
            found.append(
                {k: case[k] for k in ("case_id", "order_id", "complaint", "created_at")}
                | {"decided": decided}
            )
    return found


def record(office: Office, case_id: str) -> dict:
    """The full decision record of a case."""
    store, case = office.store, office.store.case(case_id)
    if case is None:
        raise NotAllowed("There is no such case.")
    rows = store.read_audit(case_id)
    decision = last_decision(rows)
    open_case = case["status"] == "with_person"
    level = Level(decision["level"]) if decision else Level.SHADOW
    proposed = proposal(decision)
    hidden = open_case and level is Level.SHADOW and proposed is not None
    order = office.shop.get_order(case["customer_id"], case["order_id"])
    trail = [{"at": r["at"], "event": r["event"], "detail": r["detail"]} for r in rows]
    if hidden:  # shadow: the reviewer decides first and sees ADRIAN's view afterwards
        trail = [t for t in trail if t["event"] != "decision"]
    return {
        "case": case,
        "order": order.model_dump(mode="json") if order else None,
        "messages": store.messages_of(case_id),
        "payment": store.compensation_for(case["order_id"]),
        "decision": None if hidden else decision,
        "proposed": None if hidden else proposed,
        "proposal_hidden": hidden,
        "busy": case_id in office.jobs.busy_cases(office.company.tenant_id),
        "trail": trail,
        "refusals": REFUSALS,
    }


def _judge(
    office: Office,
    case_id: str,
    kind: str,
    decided: str,
    by: str,
    agreed: bool | None = None,
    confirmed: ClaimType | None = None,
) -> None:
    """Record a person's decision, and lower ADRIAN's level if it is now wrong too often."""
    decision = last_decision(office.store.read_audit(case_id))
    proposed = proposal(decision)
    claim_type = ClaimType(decision["evidence"]["claim_type"]) if decision else ClaimType.OTHER
    if agreed is None and proposed:
        agreed = proposed == decided
    control = office.control
    control.add_review(
        case_id=case_id,
        kind=kind,
        claim_type=claim_type.value,
        proposed=proposed,
        decided=decided,
        agreed=agreed,
        confirmed_type=confirmed.value if confirmed else None,
        by=by,
    )
    level = control.level(claim_type)
    if must_drop(level, *control.record(claim_type), office.company.autonomy):
        control.set_level(claim_type, Level(level - 1), "ADRIAN", "people disagreed too often")


def decide(
    office: Office,
    user: User,
    case_id: str,
    action: Action,
    reason: str = "",
    confirmed: ClaimType | None = None,
) -> str:
    """A person's decision on a waiting case. Returns what the customer was told."""
    store = office.store
    case = store.case(case_id)
    if case is None:
        raise NotAllowed("There is no such case.")
    if case_id in office.jobs.busy_cases(office.company.tenant_id):
        raise NotAllowed("A new message has just arrived. Please wait a moment and look again.")
    order = order_of(office, case)
    if action is Action.REFUSE:
        if reason not in REFUSALS:
            raise NotAllowed("Please choose a reason.")
    elif action in (Action.REFUND, Action.REPLACE):
        over = order.amount_paise > office.company.people.reviewer_limit_rupees * 100
        if over and user.role != "manager":
            raise NotAllowed("Only a manager may approve this amount.")
        if action is Action.REPLACE and not order.in_stock:
            raise NotAllowed("This product is out of stock.")
        if store.compensation_for(order.order_id):
            raise NotAllowed("This order already has a payment. A manager must settle it first.")
    else:
        raise NotAllowed("Choose refund, replace or refuse.")
    if not store.move_case(case_id, "with_person", "deciding"):
        raise NotAllowed("This case is not waiting for a decision.")
    try:
        store.write_audit(
            case_id,
            "person_decision",
            {"action": action.value, "reason": reason, "claim_type": confirmed, "by": user.name},
        )
        if action is Action.REFUSE:
            told = (
                "A person reviewed your claim. We can't offer a refund or replacement because "
                f"{REFUSALS[reason]}. If you think this is wrong, reply here and we'll look again."
            )
        else:
            ruling = Ruling(action=action, amount_paise=order.amount_paise)
            succeeded, _ = pay(store, office.shop, order, case_id, ruling)
            if not succeeded:
                raise NotAllowed("The store did not confirm. A manager must check and settle it.")
            what = (
                f"Your refund of {rupees(order.amount_paise)} has been issued."
                if action is Action.REFUND
                else f"Your replacement {order.product} has been ordered."
            )
            told = f"A person reviewed your claim. {what}"
            if office.shop.simulated:
                told += " (Demo: this is simulated and no money moves.)"
    except BaseException:
        store.move_case(case_id, "deciding", "with_person")
        raise
    store.add_message(case_id, "person", told)
    store.move_case(case_id, "deciding", "closed")
    _judge(office, case_id, "decision", action.value, user.name, confirmed=confirmed)
    return told


def write(office: Office, user: User, case_id: str, text: str) -> None:
    """A person's own words to the customer. The case stays with people."""
    case = office.store.case(case_id)
    if case is None or case["status"] != "with_person":
        raise NotAllowed("This case is not with a person.")
    if not text.strip() or len(text) > 2000:
        raise NotAllowed("Please write up to 2,000 characters.")
    office.store.write_audit(case_id, "person_message", {"by": user.name})
    office.store.add_message(case_id, "person", text.strip())


def spot_check(office: Office, user: User, case_id: str, right: bool) -> None:
    if case_id not in {c["case_id"] for c in spot_checks(office)}:
        raise NotAllowed("This case is not waiting for a check.")
    office.store.write_audit(case_id, "spot_check", {"right": right, "by": user.name})
    decided = proposal(last_decision(office.store.read_audit(case_id)))
    _judge(office, case_id, "spot_check", decided if right else "different", user.name, right)


def settle(office: Office, user: User, case_id: str, went_through: bool) -> None:
    """After an unconfirmed payment, a manager looks in the store and says what really happened."""
    store, case = office.store, office.store.case(case_id)
    slot = store.compensation_for(case["order_id"]) if case else None
    if not slot or slot["status"] == "done":
        raise NotAllowed("There is no unconfirmed payment on this order.")
    if case["status"] != "with_person":
        raise NotAllowed("This case is not with a person.")
    store.write_audit(case_id, "payment_settled", {"went_through": went_through, "by": user.name})
    if not went_through:
        store.release_compensation(case["order_id"])
        return
    store.finish_compensation(case["order_id"], "done", f"CONFIRMED-BY-{user.name}")
    done = "refund has been issued" if slot["action"] == "refund" else "replacement was ordered"
    store.add_message(case_id, "person", f"A person checked your claim. Your {done}.")
    store.move_case(case_id, "with_person", "closed")


def move_level(office: Office, user: User, claim_type: ClaimType, up: bool) -> Level:
    """Only a manager reaches this. Up needs the record to allow it; down is always allowed."""
    control = office.control
    level = control.level(claim_type)
    if up:
        why = why_not_up(level, *control.record(claim_type), office.company.autonomy)
        if why:
            raise NotAllowed(f"Not yet: {why}.")
    elif level is Level.SHADOW:
        raise NotAllowed("Already at the lowest level.")
    new = Level(level + 1 if up else level - 1)
    control.set_level(claim_type, new, user.name, "manager's decision")
    return new
