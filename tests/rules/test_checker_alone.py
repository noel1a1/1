"""The checker must hold even if everything before it goes wrong, so it is tested by itself."""

from datetime import timedelta

import pytest

from adrian.domain.models import (
    Action,
    BillCheck,
    Category,
    ClaimType,
    Evidence,
    Flag,
    Order,
    PhotoCheck,
    Plan,
    PolicyHit,
    RiskCheck,
)
from adrian.rules.checker import check
from tests.conftest import TODAY

PAY = Plan(action=Action.REFUND, policy_id="DMG-1", source="llm")
HIT = PolicyHit(section_id="DMG-1", title="t", text="t", score=0.9, version="1")
GOOD = Evidence(
    text="broken",
    claim_type=ClaimType.DAMAGED,
    claim_confidence=0.99,
    preference=Action.REFUND,
    photo=PhotoCheck(usable=True, damage_score=0.99, item_match_score=0.99),
    policies=(HIT,),
    risk=RiskCheck(score=0.01),
)
ORDER = Order(
    tenant_id="demokart",
    order_id="X",
    customer_id="C",
    product="mug",
    amount_paise=100,
    delivered_on=TODAY - timedelta(days=1),
    in_stock=True,
)


def rule(company, evidence=None, order=None, paid=False, plan=PAY):
    e = GOOD.model_copy(update=evidence or {})
    o = ORDER.model_copy(update=order or {})
    return check(plan, e, o, company, TODAY, paid).action


def test_a_perfect_claim_is_approved(company):
    assert rule(company) is Action.REFUND


@pytest.mark.parametrize("flag", list(Flag))
def test_every_flag_stops_a_payout(company, flag):
    assert rule(company, {"flags": frozenset({flag})}) is Action.ESCALATE


@pytest.mark.parametrize(
    "evidence",
    [
        {"claim_type": ClaimType.DEFECTIVE},
        {"claim_confidence": 0.1},
        {"claim_confidence": float("nan")},
        {"policies": ()},
        {"speech_unclear": True},
        {"preference": None},
        {"preference": Action.REPLACE},
        {"photo": None},
        {"risk": None},
        {"risk": RiskCheck(score=0.9)},
        {"bill": BillCheck(total_paise=None, matches_order=False)},
        {"bill": BillCheck(total_paise=999, matches_order=False)},
        {"photo": PhotoCheck(usable=False, damage_score=1, item_match_score=1)},
        {"photo": PhotoCheck(usable=True, damage_score=0.1, item_match_score=1)},
        {"photo": PhotoCheck(usable=True, damage_score=1, item_match_score=0.1)},
    ],
)
def test_each_gap_in_the_evidence_stops_a_payout(company, evidence):
    assert rule(company, evidence) in (Action.ASK, Action.ESCALATE)


@pytest.mark.parametrize(
    "order",
    [
        {"delivered_on": None},
        {"delivered_on": TODAY + timedelta(days=1)},
        {"delivered_on": TODAY - timedelta(days=8)},
        {"amount_paise": 200_001},
        {"category": Category.PERISHABLE},
        {"category": Category.FURNITURE},
    ],
)
def test_each_order_problem_stops_a_payout(company, order):
    assert rule(company, order=order) is Action.ESCALATE


def test_the_limits_themselves_are_allowed(company):
    edge = {"delivered_on": TODAY - timedelta(days=7), "amount_paise": 200_000}
    assert rule(company, order=edge) is Action.REFUND


def test_an_order_already_compensated_stops_a_payout(company):
    assert rule(company, paid=True) is Action.ESCALATE


def test_replacement_needs_stock(company):
    plan = Plan(action=Action.REPLACE, policy_id="DMG-1")
    wants = {"preference": Action.REPLACE}
    assert rule(company, wants, {"in_stock": False}, plan=plan) is Action.ESCALATE
