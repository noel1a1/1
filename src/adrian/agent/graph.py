"""One claim, start to finish, as a LangGraph flow:

    listen -> understand -> plan -> check -> act -> queue

Any model failure becomes a flag, and a flag always leads to a person.
"""

import logging
import math
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, date, datetime
from typing import TypedDict

from langgraph.graph import END, START, StateGraph
from PIL import Image

from adrian.agent.queue import REASONS, queue_order
from adrian.agent.replies import write_reply
from adrian.domain.models import (
    Action,
    BillCheck,
    ClaimInput,
    ClaimResult,
    ClaimType,
    Evidence,
    Flag,
    Order,
    PhotoCheck,
    Plan,
    RiskCheck,
    RiskFacts,
    Ruling,
)
from adrian.integrations.base import StoreAdapter
from adrian.knowledge.search import PolicySearch
from adrian.models.base import (
    BillReader,
    ClaimClassifier,
    CopyFinder,
    PhotoModel,
    Planner,
    RiskModel,
    SentimentModel,
    SpeechModel,
)
from adrian.privacy.photos import BadPhoto, clean_photo
from adrian.privacy.redact import redact
from adrian.rules.checker import check, days_since_delivery
from adrian.rules.screening import preference, screen
from adrian.settings import Company
from adrian.storage.store import Store, new_case_id

log = logging.getLogger("adrian")

NOT_FOUND = "I couldn't find that order or case on your account. Please check the number."
STATUS = {
    Action.ASK: "waiting_for_customer",
    Action.ESCALATE: "with_person",
    Action.ANSWER: "waiting_for_customer",
    Action.REFUSE: "closed",
    Action.REFUND: "closed",
    Action.REPLACE: "closed",
}


class OrderNotFound(LookupError):
    """The order or case does not exist for this customer. Both look the same from outside."""


@dataclass(frozen=True)
class Parts:
    company: Company
    store: Store
    shop: StoreAdapter
    speech: SpeechModel
    classifier: ClaimClassifier
    vision: PhotoModel
    policies: PolicySearch
    planner: Planner
    sentiment: SentimentModel
    copies: CopyFinder
    bills: BillReader
    risk: RiskModel


class State(TypedDict, total=False):
    claim: ClaimInput
    order: Order
    case_id: str
    earlier: dict | None
    new_text: str
    complaint: str
    speech_unclear: bool
    failures: list[str]
    photo_hash: str | None
    evidence: Evidence
    plan: Plan
    ruling: Ruling
    succeeded: bool
    reply: str


class Adrian:
    def __init__(self, parts: Parts, today: Callable[[], date] = date.today):
        self.p = parts
        self._today = today
        graph = StateGraph(State)
        steps = [self._listen, self._understand, self._plan, self._check, self._act, self._queue]
        names = ["listen", "understand", "make_plan", "check_plan", "act", "queue"]
        for name, step in zip(names, steps, strict=True):
            graph.add_node(name, step)
        for start, end in zip([START, *names], [*names, END], strict=True):
            graph.add_edge(start, end)
        self._graph = graph.compile()

    def handle(self, claim: ClaimInput) -> ClaimResult:
        order = self.p.shop.get_order(claim.customer_id, claim.order_id)
        earlier = None
        if claim.case_id:
            earlier = self.p.store.get_case(claim.case_id, claim.customer_id)
        if (
            order is None
            or order.tenant_id != self.p.company.tenant_id
            or (claim.case_id and (earlier is None or earlier["order_id"] != order.order_id))
        ):
            raise OrderNotFound(NOT_FOUND)

        state = self._graph.invoke(
            {
                "claim": claim,
                "order": order,
                "earlier": earlier,
                "case_id": claim.case_id or new_case_id(),
                "failures": [],
            }
        )
        return ClaimResult(
            case_id=state["case_id"],
            action=state["ruling"].action,
            succeeded=state["succeeded"],
            reply=state["reply"],
            evidence=state["evidence"],
            plan=state["plan"],
            ruling=state["ruling"],
            transcript=state["new_text"] if claim.audio else "",
            created_at=datetime.now(UTC),
        )

    def _try(self, failures: list[str], name: str, work: Callable, default):
        """Run a model. If it fails, note the failure and carry on to an escalation."""
        try:
            return work()
        except Exception as error:
            log.warning("%s failed: %s", name, type(error).__name__)
            failures.append(name)
            return default

    def _listen(self, s: State) -> State:
        claim, failures = s["claim"], list(s["failures"])
        spoken, unclear = "", False
        if claim.audio:
            heard = self._try(
                failures, "speech", lambda: self.p.speech.transcribe(claim.audio), None
            )
            if heard:
                spoken = heard.text
                sure = heard.mean_logprob >= self.p.company.thresholds.speech_min_logprob
                unclear = not spoken.strip() or math.isnan(heard.mean_logprob) or not sure
        new_text = redact("\n".join(t for t in (claim.text.strip(), spoken.strip()) if t))
        before = s["earlier"]["complaint"] if s["earlier"] else ""
        return {
            "new_text": new_text,
            "complaint": "\n".join(t for t in (before, new_text) if t),
            "speech_unclear": unclear,
            "failures": failures,
        }

    def _look(self, s: State, failures: list[str]) -> tuple[PhotoCheck | None, str | None, bool]:
        """Return the photo check, the photo's hash and whether it was used on another order."""
        claim, order, earlier = s["claim"], s["order"], s["earlier"]
        reused = False
        if claim.photo:
            try:
                image, jpeg, digest = clean_photo(claim.photo)
            except BadPhoto:
                return PhotoCheck(usable=False, damage_score=0, item_match_score=0), None, False
            reused = self.p.store.add_photo(digest, order.order_id, jpeg) or self._try(
                failures, "photo copies", lambda: self._edited_copy(image, digest, order), False
            )
        elif earlier and earlier["photo_hash"]:
            digest = earlier["photo_hash"]
            image, _, _ = clean_photo(self.p.store.get_photo(digest, order.order_id) or b"")
        else:
            return None, None, False
        result = self._try(
            failures, "vision", lambda: self.p.vision.check(image, order.product), None
        )
        return result, digest, reused

    def _read_bill(self, s: State, failures: list[str]) -> BillCheck | None:
        """Keeps only the total. The picture is dropped, because bills show names and addresses."""
        if not s["claim"].bill:
            return None
        try:
            image, _, _ = clean_photo(s["claim"].bill)
        except BadPhoto:
            return BillCheck(total_paise=None, matches_order=False)
        total = self._try(failures, "bill reader", lambda: self.p.bills.total_paise(image), None)
        return BillCheck(total_paise=total, matches_order=total == s["order"].amount_paise)

    def _risk(self, order: Order, photo: PhotoCheck | None, bill: BillCheck | None) -> RiskCheck:
        others = len(self.p.shop.orders_for(order.customer_id)) - 1
        claimed = self.p.store.other_claimed_orders(order.customer_id, order.order_id)
        seen = photo if photo and photo.usable else None
        facts = RiskFacts(
            earlier_claims=claimed,
            claim_share=min(claimed / others, 1) if others > 0 else None,
            amount_rupees=order.amount_paise / 100,
            days_since_delivery=days_since_delivery(order, self._today()),
            damage_score=seen.damage_score if seen else None,
            item_match_score=seen.item_match_score if seen else None,
            bill_differs=bool(bill and bill.total_paise is not None and not bill.matches_order),
        )
        return self.p.risk.check(facts)

    def _edited_copy(self, image: Image.Image, digest: str, order: Order) -> bool:
        store, finder = self.p.store, self.p.copies
        description = finder.describe(image)
        store.describe_photo(digest, description)
        return finder.is_copy(
            image,
            description,
            store.photos_of_other_orders(order.order_id),
            lambda name: clean_photo(store.photo_by_hash(name))[0],
        )

    def _understand(self, s: State) -> State:
        failures, text = list(s["failures"]), s["complaint"]
        claim_type, confidence = self._try(
            failures, "classifier", lambda: self.p.classifier.predict(text), (ClaimType.OTHER, 0.0)
        )
        photo, photo_hash, reused = self._look(s, failures)
        bill = self._read_bill(s, failures)
        risk = self._try(failures, "risk", lambda: self._risk(s["order"], photo, bill), None)
        policies = self._try(
            failures,
            "policy search",
            lambda: self.p.policies.search(claim_type, text, s["order"]),
            (),
        )
        asked, with_person = self.p.store.order_history(s["order"].order_id)

        flags = set(screen(text))
        if reused:
            flags.add(Flag.REUSED_PHOTO)
        if failures:
            flags.add(Flag.MODEL_FAILURE)
        if with_person:
            flags.add(Flag.WANTS_PERSON)
        evidence = Evidence(
            text=text,
            latest=s["new_text"],
            claim_type=claim_type,
            claim_confidence=confidence,
            preference=preference(s["new_text"]) or preference(text),
            photo=photo,
            bill=bill,
            risk=risk,
            policies=policies,
            flags=frozenset(flags),
            speech_unclear=s["speech_unclear"],
            questions_asked=asked,
            asked=frozenset(self.p.store.asked(s["case_id"])),
        )
        return {"evidence": evidence, "photo_hash": photo_hash, "failures": failures}

    def _plan(self, s: State) -> State:
        failures = list(s["failures"])
        fallback = Plan(action=Action.ESCALATE, reason="planner failed", source="fallback")
        plan = self._try(
            failures, "planner", lambda: self.p.planner.plan(s["evidence"], s["order"]), fallback
        )
        return {"plan": plan, "failures": failures}

    def _check(self, s: State) -> State:
        paid = self.p.store.compensation_for(s["order"].order_id) is not None
        ruling = check(s["plan"], s["evidence"], s["order"], self.p.company, self._today(), paid)
        return {"ruling": ruling}

    def _act(self, s: State) -> State:
        order, case_id, ruling = s["order"], s["case_id"], s["ruling"]
        store = self.p.store
        # Written first. If this fails, the exception stops the claim before any action.
        store.write_audit(
            case_id,
            "decision",
            {
                "order_id": order.order_id,
                "evidence": s["evidence"].model_dump(mode="json"),
                "plan": s["plan"].model_dump(mode="json"),
                "ruling": ruling.model_dump(mode="json"),
                "failures": s["failures"],
                "llm": self.p.company.llm.model,
            },
        )
        succeeded = True
        if ruling.action in (Action.REFUND, Action.REPLACE):
            succeeded, ruling = self._compensate(order, case_id, ruling)

        reply = write_reply(
            company=self.p.company,
            order=order,
            case_id=case_id,
            complaint=s["complaint"],
            ruling=ruling,
            succeeded=succeeded,
            policies=s["evidence"].policies,
            today=self._today(),
            simulated=self.p.shop.simulated,
        )
        earlier = s["earlier"]
        store.save_case(
            case_id=case_id,
            customer_id=order.customer_id,
            order_id=order.order_id,
            complaint=s["complaint"],
            photo_hash=s["photo_hash"],
            questions_asked=(earlier["questions_asked"] if earlier else 0)
            + (ruling.action is Action.ASK),
            status=STATUS[ruling.action],
            last_reply=reply,
            created_at=earlier["created_at"] if earlier else datetime.now(UTC).isoformat(),
        )
        return {"ruling": ruling, "succeeded": succeeded, "reply": reply}

    def _queue(self, s: State) -> State:
        """Runs last, after the decision and the reply, so sentiment cannot reach either (rule 5).

        A failure here only costs the claim its place among upset customers.
        """
        if s["ruling"].action is not Action.ESCALATE:
            return {}
        negativity = self._try([], "sentiment", lambda: self._negativity(s["complaint"]), None)
        # The case is already saved as waiting, so it stays in the queue even if this fails.
        self._try(
            [],
            "queue",
            lambda: self.p.store.put_in_queue(s["case_id"], s["evidence"].flags, negativity),
            None,
        )
        return {}

    def _negativity(self, text: str) -> float:
        score = self.p.sentiment.negativity(text)
        if not 0 <= score <= 1:  # also catches NaN
            raise ValueError("sentiment score out of range")
        return score

    def waiting(self, now: datetime | None = None) -> list[dict]:
        """Claims that need a person, most urgent first, each with the reason for its place."""
        company, now = self.p.company, now or datetime.now(UTC)
        keyed = [
            (queue_order(c, now, company.queue.overdue_hours, company.queue.upset_score), c)
            for c in self.p.store.waiting_cases()
        ]
        keyed.sort(key=lambda pair: pair[0])
        return [{**case, "why": REASONS[key[0]]} for key, case in keyed]

    def _compensate(self, order: Order, case_id: str, ruling: Ruling) -> tuple[bool, Ruling]:
        store, shop = self.p.store, self.p.shop
        if not store.reserve_compensation(
            order.order_id, case_id, ruling.action.value, ruling.amount_paise
        ):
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
            store.write_audit(case_id, "action_failed", {"error": type(error).__name__})
            return False, Ruling(action=Action.ESCALATE, reasons=("store did not confirm",))
        store.finish_compensation(order.order_id, "done", reference)
        store.write_audit(
            case_id, "action_done", {"action": ruling.action.value, "reference": reference}
        )
        return True, ruling


__all__ = ["Adrian", "OrderNotFound", "Parts"]
