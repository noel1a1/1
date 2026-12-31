"""The planning agent: it can look, choose a step, and nothing else. No Ollama needed."""

from datetime import timedelta

import pytest

from adrian.agent.planner import HybridPlanner, PlannerError, PlanReply
from adrian.agent.tools import AgentPlanner, AgentReply
from adrian.domain.models import Action, ClaimType, Evidence, Order, PhotoCheck, Plan, Question
from adrian.knowledge.search import PolicySearch
from adrian.models.next_step import LearnedPlanner
from tests.conftest import TODAY, WordEmbedder
from tests.test_llama_planner import Chat

ORDER = Order(
    tenant_id="demokart",
    order_id="X",
    customer_id="C",
    product="vase",
    amount_paise=100,
    delivered_on=TODAY - timedelta(days=3),
    in_stock=True,
)
ASK = PlanReply(reason="r", step="ask")
QUOTE = PlanReply(reason="r", step="quote_policy")


def look(step):
    return AgentReply(reason="r", step=step)


@pytest.fixture
def agent(company):
    search = PolicySearch(0.01, WordEmbedder())

    def make(*replies):
        planner = AgentPlanner(
            company, lambda q, o: search.search(ClaimType.OTHER, q, o), lambda: TODAY
        )
        planner._llm = Chat(*replies)
        return planner

    return make


def evidence(text="How long do refunds take to reach my card?", **extra):
    search = PolicySearch(0.01, WordEmbedder())
    facts = {
        "text": text,
        "claim_type": ClaimType.OTHER,
        "claim_confidence": 0.3,
        "policies": search.search(ClaimType.OTHER, text, ORDER),
    }
    return Evidence(**facts | extra)


def test_it_reads_the_order_then_decides(agent):
    planner = agent(look("read_order"), ASK)
    plan = planner.plan(evidence(), ORDER)
    assert plan.action is Action.ASK and "read_order" in plan.source
    assert '"days_since_delivery": 3' in planner._llm.seen[-1][-1].content


def test_it_reads_the_policy_then_quotes_it(agent):
    planner = agent(look("read_policy"), QUOTE)
    plan = planner.plan(evidence(), ORDER)
    assert plan.action is Action.ANSWER and plan.policy_id == "REF-1"
    assert "7 working days" in planner._llm.seen[-1][-1].content


def test_looking_twice_at_the_same_thing_fails(agent):
    with pytest.raises(PlannerError):
        agent(look("read_order"), look("read_order")).plan(evidence(), ORDER)


def test_it_cannot_look_for_ever(agent):
    planner = agent(look("read_order"), look("read_policy"), ASK)
    schemas = []
    planner._llm.with_structured_output = lambda schema, method: (
        schemas.append(schema) or planner._llm
    )
    planner.plan(evidence(), ORDER)
    assert schemas == [AgentReply, AgentReply, PlanReply]


@pytest.mark.parametrize("step", ["refund", "replace", "refuse", "delete_order"])
def test_rule_01_no_tool_can_pay_or_change_anything(step):
    with pytest.raises(ValueError):
        AgentReply(reason="r", step=step)


def test_the_customer_never_sees_the_order_through_the_policy_tool(agent):
    found = agent()._look_up("read_policy", "refund", ORDER)
    assert set(found) == {"policy"}


# Answers from the policy
def quoting(world, section="REF-1", **extra):
    world.classifier.result = (ClaimType.OTHER, 0.9)
    world.llm.result = Plan(
        action=Action.ANSWER, policy_id=section, question=Question.DESCRIBE, source="fake"
    )
    return world.send("Refunds go back to original card UPI wallet within working days", **extra)


def test_a_policy_answer_is_word_for_word(world):
    result = quoting(world, photo=None)
    text = next(p.text for p in result.evidence.policies if p.section_id == "REF-1")
    assert result.action is Action.ANSWER and text in result.reply
    assert "To continue your claim" in result.reply and world.shop.calls == []


def test_a_made_up_section_is_not_quoted(world):
    assert quoting(world, "XYZ-9", photo=None).action is Action.ESCALATE


def test_a_poor_match_is_not_quoted(world):
    world.classifier.result = (ClaimType.DEFECTIVE, 0.2)
    world.llm.result = Plan(action=Action.ANSWER, policy_id="DEF-1", source="fake")
    assert world.send("zzz", photo=None).action is Action.ESCALATE


def test_a_question_is_answered_even_when_the_claim_type_is_unclear(world):
    world.classifier.result = (ClaimType.OTHER, 0.1)
    world.llm.result = Plan(action=Action.ANSWER, policy_id="REF-1", source="fake")
    text = "Refunds go back to original card UPI wallet within working days"
    assert world.send(text, photo=None).action is Action.ANSWER


def test_the_answer_fits_the_newest_question(world):
    from adrian.agent.planner import next_plan

    class Quotes:
        def plan(self, evidence, order):
            return next_plan("quote_policy", evidence, Question.PHOTO, "r", "fake")

    first = world.send("My mug arrived damaged, broken, cracked, report delivery", photo=None)
    world.classifier.result = (ClaimType.OTHER, 0.1)
    world.llm = Quotes()
    text = "Refunds go back to original card UPI wallet within working days"
    result = world.send(text, photo=None, case_id=first.case_id)
    assert result.ruling.policy_id == "REF-1"


def test_a_side_question_does_not_change_the_complaint(world):
    first = world.send("My mug arrived broken, refund", photo=None)
    world.classifier.result = (ClaimType.OTHER, 0.1)
    world.llm.result = Plan(action=Action.ANSWER, policy_id="REF-1", source="fake")
    text = "Refunds go back to original card UPI wallet within working days"
    assert world.send(text, photo=None, case_id=first.case_id).action is Action.ANSWER
    saved = world.store.get_case(first.case_id, "C-01")["complaint"]
    assert saved == "My mug arrived broken, refund"


# The learned ranking takes over when the LLM fails
class Fails:
    def plan(self, evidence, order):
        raise PlannerError("down")


def test_the_ranking_takes_over(company):
    planner = HybridPlanner(company, Fails(), LearnedPlanner(company, WideEmbedder()))
    plan = planner.plan(evidence(), ORDER)
    assert plan.source == "learned ranking"
    assert plan.action in (Action.ASK, Action.ANSWER, Action.ESCALATE)


def test_without_a_ranking_the_failure_is_raised(company):
    with pytest.raises(PlannerError):
        HybridPlanner(company, Fails()).plan(evidence(), ORDER)


class WideEmbedder(WordEmbedder):
    """384 numbers, the size the saved ranking expects."""

    def question(self, text):
        import numpy as np

        return np.resize(super().question(text), 384)


# Words that explain why there is no photo reach the LLM on the second turn
def test_no_photo_the_second_time_is_judged_by_the_llm(world):
    world.llm.result = Plan(action=Action.ESCALATE, reason="no camera", source="fake")
    first = world.send("My mug arrived broken, refund", photo=None)
    assert first.ruling.question is Question.PHOTO and world.llm.calls == 0
    second = world.send("My phone has no camera", photo=None, case_id=first.case_id)
    assert second.action is Action.ESCALATE and world.llm.calls == 1


def test_the_llm_sees_the_newest_words(agent):
    planner = agent(ASK)
    blurred = PhotoCheck(usable=True, damage_score=0, item_match_score=1)
    planner.plan(evidence("old words\nnew words", latest="new words", photo=blurred), ORDER)
    assert "old words" not in planner._llm.seen[0][-1].content
