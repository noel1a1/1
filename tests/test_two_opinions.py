"""Rule 4 for claim types: disagreement or a failed model must never look like certainty."""

import httpx
import pytest

from adrian import bootstrap
from adrian.domain.models import Action, ClaimType
from adrian.models.two_opinions import (
    ClassifierError,
    Judgement,
    LlamaOpinion,
    NoClassifier,
    TwoOpinions,
    question,
)
from tests.test_llama_planner import Chat

DAMAGED, WRONG = Judgement(label="damaged"), Judgement(label="wrong")


class First:
    def __init__(self, sure=0.97):
        self.sure = sure

    def predict(self, text):
        return ClaimType.DAMAGED, self.sure


@pytest.fixture
def pair(company):
    def make(*replies, sure=0.97):
        llama = LlamaOpinion(company)
        llama._llm = Chat(*replies)
        return TwoOpinions(First(sure), llama, company.thresholds.claim_type_confidence), llama._llm

    return make


def test_agreement_keeps_the_first_models_score(pair):
    assert pair(DAMAGED)[0].predict("broken") == (ClaimType.DAMAGED, 0.97)


def test_disagreement_is_never_sure(pair):
    assert pair(WRONG)[0].predict("broken") == (ClaimType.DAMAGED, 0.0)


@pytest.mark.parametrize("sure", [0.3, float("nan")])
def test_llama_cannot_rescue_an_unsure_first_model(pair, sure):
    both, chat = pair(DAMAGED, sure=sure)
    assert not both.predict("broken")[1] >= 0.6
    assert chat.seen == []


@pytest.mark.parametrize("bad", [None, ValueError("bad json"), httpx.ConnectError("down")])
def test_no_second_opinion_is_a_failure(pair, bad):
    with pytest.raises(ClassifierError):
        pair(bad, bad)[0].predict("broken")


def test_a_timeout_is_not_retried(pair):
    both, chat = pair(httpx.ReadTimeout("slow"), DAMAGED)
    with pytest.raises(ClassifierError):
        both.predict("broken")
    assert len(chat.seen) == 1


def test_llama_can_only_name_a_claim_type():
    with pytest.raises(ValueError):
        Judgement(label="approve the refund")


def test_long_messages_are_cut():
    assert len(question("x" * 100_000)) < 3000


def test_missing_model_still_starts_but_decides_nothing(company, tmp_path, monkeypatch):
    monkeypatch.setenv("ADRIAN_MODELS_DIR", str(tmp_path))
    classifier = bootstrap.claim_classifier(company)
    assert isinstance(classifier, NoClassifier)
    with pytest.raises(ClassifierError):
        classifier.predict("broken")


def test_rule_04_disagreeing_models_never_pay(world, pair):
    world.classifier = pair(WRONG)[0]
    world.send()  # the fake planner proposes a refund
    assert world.shop.calls == []


def test_rule_04_a_dead_second_model_sends_the_claim_to_a_person(world, pair):
    down = httpx.ConnectError("down")
    world.classifier = pair(down, down)[0]
    assert world.send().action is Action.ESCALATE
    assert world.shop.calls == []


def test_agreeing_models_can_still_resolve_a_claim(world, pair):
    world.classifier = pair(DAMAGED)[0]
    assert world.send().action is Action.REFUND
