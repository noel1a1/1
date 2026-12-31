"""The only code that pays. Both ADRIAN and people go through it, so rule 7 covers both."""

from adrian.domain.models import Action, Order, Ruling
from adrian.integrations.base import StoreAdapter
from adrian.storage.store import Store


def pay(
    store: Store, shop: StoreAdapter, order: Order, case_id: str, ruling: Ruling
) -> tuple[bool, Ruling]:
    """Take the order's single slot, then act. The caller has already written the decision."""
    if not store.reserve_compensation(
        order.order_id, case_id, ruling.action.value, ruling.amount_paise
    ):
        taken = store.compensation_for(order.order_id)
        if taken["case_id"] == case_id and taken["status"] == "done":
            return True, ruling  # this very claim was paid just before a crash
        store.write_audit(case_id, "blocked", {"reason": "order already compensated"})
        return False, Ruling(action=Action.ESCALATE, reasons=("order already compensated",))
    key = f"{order.tenant_id}:{order.order_id}"
    try:
        if not shop.simulated:
            raise RuntimeError("real payments are switched off in this project")
        if ruling.action is Action.REFUND:
            reference = shop.refund(order, ruling.amount_paise, key)
        else:
            reference = shop.replace(order, key)
    except Exception as error:
        # It may or may not have gone through, so the slot stays taken and a person checks.
        store.finish_compensation(order.order_id, "unknown", None)
        if store.compensation_for(order.order_id)["status"] == "done":
            return True, ruling  # the store's own message confirmed it in the meantime
        store.write_audit(case_id, "action_failed", {"error": type(error).__name__})
        return False, Ruling(action=Action.ESCALATE, reasons=("store did not confirm",))
    store.finish_compensation(order.order_id, "done", reference)
    store.write_audit(
        case_id, "action_done", {"action": ruling.action.value, "reference": reference}
    )
    return True, ruling
