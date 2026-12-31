import pytest
from pydantic import ValidationError

from adrian.domain.models import Action, ClaimType, PhotoCheck, Question
from adrian.models.claim_type import TfidfClassifier
from adrian.settings import Company
from tests.conftest import make_photo


def test_replacement(world):
    result = world.send("My mug arrived broken, please replace it")
    assert result.action is Action.REPLACE and "has been ordered" in result.reply


def test_replacement_out_of_stock_goes_to_a_person(world):
    result = world.send("Lamp broken, replace it", customer_id="C-02", order_id="DK-1005")
    assert result.action is Action.ESCALATE and not world.shop.calls


def test_late_report_is_refused_with_the_policy(world):
    result = world.send(order_id="DK-1003")
    assert result.action is Action.REFUSE and "Policy DMG-" in result.reply
    assert "talk to a person" in result.reply


def test_undelivered_order_goes_to_a_person(world):
    assert world.send(customer_id="C-02", order_id="DK-1006").action is Action.ESCALATE


def test_other_claim_types_go_to_a_person(world):
    world.classifier.result = (ClaimType.DEFECTIVE, 0.9)
    assert world.send().action is Action.ESCALATE


def test_wrong_item_in_photo_is_questioned(world):
    world.vision.result = PhotoCheck(usable=True, damage_score=0.99, item_match_score=0.1)
    assert world.send().ruling.question is Question.CLEARER_PHOTO


def test_conversation_continues_to_a_refund(world):
    first = world.send("My mug arrived broken", photo=None)
    assert first.ruling.question is Question.PHOTO
    second = world.send("", case_id=first.case_id)
    assert second.ruling.question is Question.REFUND_OR_REPLACE
    third = world.send("refund please", case_id=first.case_id, photo=None)
    assert third.action is Action.REFUND and third.case_id == first.case_id


def test_questions_run_out_even_across_new_cases(world):
    world.vision.result = PhotoCheck(usable=False, damage_score=0, item_match_score=0)
    actions = [world.send(photo=make_photo(i)).action for i in range(3)]
    assert actions == [Action.ASK, Action.ASK, Action.ESCALATE]


def test_stop_switch(world):
    world.company = world.company.model_copy(update={"automatic_actions": False})
    assert world.send().action is Action.ESCALATE and not world.shop.calls


def test_reply_includes_a_copy_of_the_complaint(world):
    assert "My mug arrived broken, I want a refund" in world.send().reply


def test_clear_claims_never_call_the_llm(world):
    world.send()
    assert world.llm.calls == 0


def test_config_typos_stop_the_app(company):
    data = company.model_dump()
    data["payouts"]["auto_limt_rupees"] = 5
    with pytest.raises(ValidationError):
        Company.model_validate(data)


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("My coffee cup came cracked, I want my money back", ClaimType.DAMAGED),
        ("mera cup tuta hua mila paisa wapas karo", ClaimType.DAMAGED),
        ("earbuds are not charging and the light does not work", ClaimType.DEFECTIVE),
    ],
)
def test_baseline_classifier(text, expected):
    assert TfidfClassifier().predict(text)[0] is expected
