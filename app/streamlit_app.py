"""Temporary Phase 0 screen. Phase 5 replaces it with the full frontend and real logins."""

import logging

import streamlit as st

from adrian.agent.replies import rupees
from adrian.domain.models import Action, ClaimInput

st.set_page_config(page_title="ADRIAN", page_icon="📦", layout="centered")

NEXT_STEP = {
    Action.ASK: "Waiting for your answer",
    Action.ESCALATE: "With a person",
    Action.ANSWER: "Question answered from the policy",
    Action.REFUSE: "Closed",
    Action.REFUND: "Refund issued (simulated)",
    Action.REPLACE: "Replacement ordered (simulated)",
}


@st.cache_resource(show_spinner="Loading the speech, photo and language models…")
def get_adrian():
    # Imported here because it takes a while, and the page should say so instead of staying blank.
    from adrian.bootstrap import build

    return build()


st.title("ADRIAN")
adrian = get_adrian()
shop, store = adrian.p.shop, adrian.p.store


def explain(result) -> None:
    """Show why ADRIAN decided this. For the demo only; customers will not see it."""
    e, plan, ruling = result.evidence, result.plan, result.ruling
    if result.transcript:
        st.markdown(f"**Heard:** {result.transcript}")
    left, middle, right = st.columns(3)
    left.metric(
        "Claim type",
        e.claim_type.value,
        f"{e.claim_confidence:.0%} sure" if e.claim_confidence else "not sure",
        "off",
    )
    if e.photo:
        middle.metric("Damage visible", f"{e.photo.damage_score:.0%}")
        right.metric("Item matches", f"{e.photo.item_match_score:.0%}")
    if e.bill:
        read = rupees(e.bill.total_paise) if e.bill.total_paise else "not readable"
        st.markdown(f"**Bill total:** {read}, {'matches' if e.bill.matches_order else 'differs'}")
    if e.risk:
        why = f" ({', '.join(e.risk.reasons)})" if e.risk.reasons else ""
        st.markdown(f"**Risk score:** {e.risk.score:.0%}{why}. Learned from invented claims.")
    st.markdown(f"**Proposed** by {plan.source}: {plan.action.value}. {plan.reason}")
    st.markdown(f"**Rule checker:** {ruling.action.value} ({', '.join(ruling.reasons)})")
    for policy in e.policies:
        st.caption(f"{policy.section_id}, {policy.title}: {policy.text}")


def claim_tab() -> None:
    from adrian.agent.graph import OrderNotFound  # slow to import; loaded by now

    customer = st.selectbox("Demo customer", shop.customers())
    orders = {
        f"{o.order_id}: {o.product}, {rupees(o.amount_paise)}": o for o in shop.orders_for(customer)
    }
    order = orders[st.selectbox("Order", list(orders))]
    if order.delivered_on:
        st.caption(f"Delivered {order.delivered_on:%d %B %Y}")
    else:
        st.caption("Not delivered yet")

    key = f"{customer}:{order.order_id}"
    chats = st.session_state.setdefault("chats", {})
    chat = chats.setdefault(key, {"case_id": None, "turns": []})
    for turn in chat["turns"]:
        with st.chat_message("user"):
            st.write(turn["said"])
        with st.chat_message("assistant"):
            st.write(turn["result"].reply)
            st.caption(NEXT_STEP[turn["result"].action])
            with st.expander("Why this decision"):
                explain(turn["result"])

    waiting = bool(chat["turns"]) and chat["turns"][-1]["result"].action in (
        Action.ASK,
        Action.ANSWER,
    )
    st.subheader("Your answer" if waiting else "What went wrong?")
    with st.form("claim", clear_on_submit=True):
        text = st.text_area("Type here in English", max_chars=2000)
        voice = st.audio_input("Or record it")
        voice_file = st.file_uploader(
            "Or add a recording (up to 3 minutes)", type=["wav", "mp3", "m4a", "mp4", "ogg"]
        )
        photo = st.file_uploader("Photo of the item", type=["jpg", "jpeg", "png", "webp"])
        bill = st.file_uploader("Photo of the bill (optional)", type=["jpg", "jpeg", "png", "webp"])
        send = st.form_submit_button("Send", type="primary")
    if not send:
        return
    recording = voice or voice_file
    if not (text.strip() or recording or photo or bill):
        st.warning("Type a message, record one, or add a photo first.")
        return
    try:
        with st.spinner("Checking your claim…"):
            result = adrian.handle(
                ClaimInput(
                    customer_id=customer,
                    order_id=order.order_id,
                    text=text,
                    audio=recording.getvalue() if recording else None,
                    photo=photo.getvalue() if photo else None,
                    bill=bill.getvalue() if bill else None,
                    case_id=chat["case_id"] if waiting else None,
                )
            )
    except OrderNotFound as error:
        st.error(str(error))
        return
    except Exception:
        logging.getLogger("adrian").exception("claim could not be processed")
        st.error("Something went wrong and your claim was not completed. Please try again.")
        return
    said = text.strip() or ("Voice message" if recording else "Photo" if photo else "Bill")
    if photo and said != "Photo":
        said += " (with photo)"
    chat["case_id"] = result.case_id
    chat["turns"].append({"said": said, "result": result})
    st.rerun()


def cases_tab() -> None:
    cases = store.list_cases()
    waiting = adrian.waiting()
    st.write(f"{len(waiting)} of {len(cases)} cases need a person.")
    st.caption(
        "Safety first, then legal, long waits and upset customers. "
        "Read-only for now: reviewers can decide cases from Phase 5."
    )
    only = st.toggle("Only show cases that need a person", value=True)
    for case in waiting if only else cases:
        place = case.get("why") or case["status"]
        with st.expander(f"{case['case_id']}, {case['order_id']}, {place}"):
            st.write(case["complaint"])
            if case["photo_hash"]:
                st.image(store.get_photo(case["photo_hash"], case["order_id"]), width=280)
            for row in store.read_audit(case["case_id"]):
                st.markdown(f"**{row['event']}** at {row['at'][:19]} UTC")
                st.json(row["detail"], expanded=False)


st.caption(
    f"AI claims assistant for {adrian.p.company.company_name}, a fictional demo store. "
    "All customers, orders and refunds are invented, and no money moves."
)
make, review = st.tabs(["Make a claim", "Cases"])
with make:
    claim_tab()
with review:
    cases_tab()
