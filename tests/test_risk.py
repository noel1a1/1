"""Claim risk: it can only send a claim to a person, and its reasons stay inside the company."""

import pytest

from adrian.domain.models import Action, Flag, PhotoCheck, RiskCheck, RiskFacts
from adrian.models.risk import FACTS, XgbRisk
from tests.conftest import make_photo

USUAL = RiskFacts(
    earlier_claims=0,
    claim_share=0,
    amount_rupees=499,
    days_since_delivery=2,
    damage_score=0.9,
    item_match_score=0.95,
)
ODD = RiskFacts(
    earlier_claims=6,
    claim_share=0.8,
    amount_rupees=9000,
    days_since_delivery=7,
    damage_score=0.1,
    item_match_score=0.2,
    bill_differs=True,
)


def test_the_saved_model_tells_usual_from_odd(company):
    model, limit = XgbRisk(), company.thresholds.risk_score
    assert model.check(USUAL).score < limit < model.check(ODD).score
    assert model.check(ODD).reasons


def test_an_honest_first_order_is_not_held_back(company):
    first = USUAL.model_copy(update={"claim_share": None})
    assert XgbRisk().check(first).score < company.thresholds.risk_score


def test_rule_05_risk_never_sees_mood_or_words():
    assert set(FACTS) == set(RiskFacts.model_fields)
    unwanted = ("sentiment", "negativity", "text", "language", "voice", "name", "customer")
    assert not [f for f in FACTS for word in unwanted if word in f]


def test_rules_06_and_14_high_risk_goes_to_a_person_in_neutral_words(world):
    world.risk.result = RiskCheck(score=0.9, reasons=("claims on other orders",))
    result = world.send()
    assert result.action is Action.ESCALATE and world.shop.calls == []
    for word in ("fraud", "risk", "suspicious", "suspect", "unusual", "claims on other orders"):
        assert word not in result.reply.lower()


@pytest.mark.parametrize("broken", [RuntimeError("down"), None])
def test_rule_04_a_missing_score_never_pays(world, broken):
    world.risk.result = broken
    assert world.send().action is Action.ESCALATE
    assert world.shop.calls == []


def test_a_failure_is_recorded(world):
    world.risk.result = RuntimeError("down")
    assert Flag.MODEL_FAILURE in world.send().evidence.flags


def test_an_unclear_photo_gets_a_question_before_risk_counts(world):
    world.risk.result = RiskCheck(score=0.9)
    world.vision.result = PhotoCheck(usable=True, damage_score=0.1, item_match_score=0.9)
    assert world.send().action is Action.ASK
    assert world.shop.calls == []


def test_low_risk_cannot_replace_a_photo(world):
    world.risk.result = RiskCheck(score=0)
    assert world.send(photo=None).action is Action.ASK


def test_past_claims_are_counted_per_customer_and_order(world):
    world.send()
    assert world.risk.facts.earlier_claims == 0
    world.send(order_id="DK-1002", photo=make_photo(5))
    assert world.risk.facts.earlier_claims == 1
    assert world.risk.facts.claim_share == 0.5
    world.send(customer_id="C-02", order_id="DK-1005", photo=make_photo(6))
    assert world.risk.facts.earlier_claims == 0
