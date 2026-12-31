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
    world.classifier.result = (ClaimType.OTHER, 0.9)
    assert world.send().action is Action.ESCALATE


@pytest.mark.parametrize(
    ("kind", "question", "answer"),
    [
        (ClaimType.WRONG, Question.PHOTO_RECEIVED, {"text": "", "photo": make_photo(3)}),
        (ClaimType.DEFECTIVE, Question.SIMPLE_CHECKS, {"text": "I tried all that, still dead"}),
        (ClaimType.MISSING, Question.WHAT_IS_MISSING, {"text": "The parcel never arrived"}),
        (ClaimType.OVERCHARGED, Question.BILL, {"text": "", "bill": make_photo(4)}),
    ],
)
def test_other_types_get_one_question_then_a_person(world, kind, question, answer):
    world.classifier.result = (kind, 0.9)
    first = world.send("Something is not right with it", photo=None)
    assert first.ruling.question is question
    second = world.send(case_id=first.case_id, **{"photo": None} | answer)
    assert second.action is Action.ESCALATE and world.shop.calls == []


def test_the_same_question_is_not_repeated(world):
    world.classifier.result = (ClaimType.WRONG, 0.9)
    first = world.send("This is not what I ordered", photo=None)
    second = world.send("I have no camera", photo=None, case_id=first.case_id)
    assert second.action is Action.ESCALATE


def test_evidence_already_given_is_not_asked_for(world):
    world.classifier.result = (ClaimType.WRONG, 0.9)
    assert world.send("This is not what I ordered").action is Action.ESCALATE


def test_an_order_still_on_its_way_goes_to_a_person(world):
    world.classifier.result = (ClaimType.MISSING, 0.9)
    result = world.send("Not here yet", photo=None, customer_id="C-02", order_id="DK-1006")
    assert result.action is Action.ESCALATE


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
