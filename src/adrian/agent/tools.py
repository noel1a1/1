"""Llama as an agent: it may look things up over a few turns before it chooses the next step.

Looking things up is one of the choices in a validated reply, not Ollama's own tool calling, which
this small model used badly (docs/PHASE_4.md). Each lookup only reads. No tool can pay, change a
record or write to a customer.
"""

import json
from collections.abc import Callable
from typing import Literal

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage
from pydantic import BaseModel, Field

from adrian.agent import planner as base
from adrian.agent.planner import LlamaPlanner, PlannerError, PlanReply, next_plan, next_question
from adrian.domain.models import Evidence, Order, Plan, PolicyHit

MAX_LOOKUPS = 2

SYSTEM = (
    base.SYSTEM.replace("best next step: can", "best next step. Can")
    + """

You may first look something up, if the answer would change your choice:
- read_order: the product, price, delivery date and stock.
- read_policy: what our written policy says about the customer's words.
You will see the result and can then choose."""
)


class AgentReply(BaseModel):
    reason: str = Field(max_length=300)
    step: Literal["ask", "quote_policy", "escalate", "read_order", "read_policy"]


LOOKUPS = (
    (
        HumanMessage(base._claim("send a photo of the damage", "Did mine come too long ago?")),
        AIMessage(json.dumps({"reason": "The delivery date decides this.", "step": "read_order"})),
        HumanMessage(json.dumps({"order": {"product": "vase", "days_since_delivery": 4}})),
        AIMessage(json.dumps({"reason": "They ask about the time limit.", "step": "quote_policy"})),
    ),
)


class AgentPlanner(LlamaPlanner):
    def __init__(
        self, company, search: Callable[[str, Order], tuple[PolicyHit, ...]], today, fuse=None
    ):
        super().__init__(company, fuse)
        self._search, self._today = search, today

    def _look_up(self, name: str, words: str, order: Order) -> dict:
        if name == "read_order":
            days = (self._today() - order.delivered_on).days if order.delivered_on else None
            return {
                "order": {
                    "product": order.product,
                    "rupees": order.amount_paise / 100,
                    "days_since_delivery": days,
                    "in_stock": order.in_stock,
                }
            }
        hits = self._search(words, order)
        return {"policy": [{"title": h.title, "text": h.text} for h in hits]}

    def plan(self, evidence: Evidence, order: Order) -> Plan:
        question = next_question(evidence, self._company)
        words = evidence.latest or evidence.text
        messages: list[BaseMessage] = [SystemMessage(SYSTEM), *self._examples()]
        for lookup in LOOKUPS:
            messages.extend(lookup)
        messages.append(HumanMessage(base._claim(base._ASKING_FOR[question], words)))
        used: list[str] = []
        while True:
            # Once it has looked twice, looking again is no longer on the list.
            schema = AgentReply if len(used) < MAX_LOOKUPS else PlanReply
            reply = self._ask(messages, schema)
            if not reply.step.startswith("read_"):
                source = " + ".join([self.source, *used])
                return next_plan(reply.step, evidence, question, reply.reason, source)
            if reply.step in used:
                raise PlannerError("the agent repeated a lookup")
            used.append(reply.step)
            found = self._look_up(reply.step, words, order)
            messages.append(AIMessage(reply.model_dump_json()))
            messages.append(HumanMessage(json.dumps(found, ensure_ascii=False)))
