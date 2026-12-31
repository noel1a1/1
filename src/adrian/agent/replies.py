"""Customer replies. Fixed wording filled from confirmed results, never written by an LLM."""

from datetime import date, timedelta

from adrian.domain.models import Action, Order, PolicyHit, Question, Ruling
from adrian.rules.checker import window_days
from adrian.settings import Company

INTRO = (
    "I'm ADRIAN, the AI assistant for {company}. "
    "You can ask for a person at any time by typing “talk to a person”."
)

QUESTIONS = {
    Question.PHOTO: "Please add a clear photo showing the whole item and the damage.",
    Question.CLEARER_PHOTO: (
        "I couldn't confirm the damage from the photo. Please send a clear, well-lit one that "
        "shows the whole {product} and the damaged part."
    ),
    Question.CLEARER_BILL: (
        "I couldn't read the total on the bill. Please send a clear, well-lit photo of the "
        "whole bill."
    ),
    Question.PHOTO_RECEIVED: (
        "Please add a clear photo of the item you received, with its label if you still have it."
    ),
    Question.SIMPLE_CHECKS: (
        "Please charge the {product} fully if it has a battery, restart it, and try another cable "
        "or socket. Don't open it. Then tell me what happens."
    ),
    Question.WHAT_IS_MISSING: (
        "Did the parcel not arrive at all, or did it arrive with something missing? If something "
        "is missing, tell me what, and add a photo of the open box and its label if you can."
    ),
    Question.BILL: "Please add a photo of the bill or payment message showing what you paid.",
    Question.DESCRIBE: "Please tell me in a sentence or two what is wrong with the {product}.",
    Question.REFUND_OR_REPLACE: "Would you like a refund or a replacement?",
    Question.CONFIRM_SPEECH: (
        "I couldn't hear the recording clearly. Please type what happened, or record it again."
    ),
}


def rupees(paise: int) -> str:
    return f"₹{paise // 100:,}" if paise % 100 == 0 else f"₹{paise / 100:,.2f}"


def write_reply(
    *,
    company: Company,
    order: Order,
    case_id: str,
    complaint: str,
    ruling: Ruling,
    succeeded: bool,
    policies: tuple[PolicyHit, ...],
    today: date,
    simulated: bool,
    first: bool = True,
) -> str:
    """`first` adds who is speaking and what was recorded. The chat marks every reply as AI."""
    resolve_by = today + timedelta(days=company.service.resolve_days)
    person = (
        f"A person will review this and decide. We aim to resolve it by {resolve_by:%d %B %Y}. "
        "You don't need to do anything now."
    )
    note = " (Demo: this is simulated and no money moves.)" if simulated else ""

    if ruling.action is Action.ASK:
        body = QUESTIONS[ruling.question or Question.DESCRIBE].format(product=order.product)
    elif ruling.action is Action.ANSWER:
        section = next(p for p in policies if p.section_id == ruling.policy_id)
        body = f"Our policy says: “{section.text}”"
        if ruling.question:
            body += "\n\nTo continue your claim: "
            body += QUESTIONS[ruling.question].format(product=order.product)
    elif ruling.action is Action.REFUND and succeeded:
        body = f"Your refund of {rupees(ruling.amount_paise)} has been issued.{note}"
    elif ruling.action is Action.REPLACE and succeeded:
        body = f"Your replacement {order.product} has been ordered.{note}"
    elif ruling.action is Action.REFUSE:
        body = (
            f"This was reported more than {window_days(order, company)} days after delivery, "
            "so I can't offer an automatic refund or replacement. "
            "If you'd like a person to review it, type “talk to a person”."
        )
    else:
        body = person

    parts = [INTRO.format(company=company.company_name)] if first else []
    parts.append(body)
    cited = next((p for p in policies if p.section_id == ruling.policy_id), None)
    if cited and ruling.action is not Action.ESCALATE:
        parts.append(f"Policy {cited.section_id}, {cited.title} (version {cited.version}).")
    if first:
        parts.append(f"Case {case_id}. Your complaint as recorded: “{complaint}”")
    return "\n\n".join(parts)
