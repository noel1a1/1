"""Rule 9: ADRIAN learns only from confirmed outcomes, within limits, and can go back."""

import numpy as np
import pytest

from adrian.domain.models import Action, ClaimType
from adrian.models.learned_type import LearnedTypes, Teacher, Versions, exam_claims
from adrian.models.two_opinions import TwoOpinions
from adrian.service.review import decide
from adrian.storage.accounts import User

WORDS = {
    ClaimType.DAMAGED: "broken cracked shattered",
    ClaimType.WRONG: "different colour instead",
    ClaimType.MISSING: "never arrived parcel",
}
EXAM = [(words, kind.value) for kind, words in WORDS.items()]


@pytest.fixture
def school(world):
    rules = world.company.learning.model_copy(update={"min_lessons": 12, "min_per_type": 3})
    world.company = world.company.model_copy(update={"learning": rules})

    class School:
        store = world.store
        teacher = Teacher(world.store, world.company, world.words, EXAM)
        versions = Versions(world.store)
        count = 0

        def confirm(self, kind, truth=None, by="ravi", times=1):
            for _ in range(times):
                self.count += 1
                case_id = f"CASE-{self.count}"
                self.store.save_case(
                    case_id=case_id,
                    customer_id="C-01",
                    order_id="DK-1001",
                    complaint=f"{WORDS[kind]} item{self.count}",
                    status="closed",
                    questions_asked=0,
                    last_reply="",
                    created_at="2026-12-30",
                )
                world.control.add_review(
                    case_id=case_id,
                    kind="decision",
                    claim_type="other",
                    proposed=None,
                    decided="refund",
                    agreed=None,
                    confirmed_type=(truth or kind).value,
                    by=by,
                )

        def good_term(self):
            for kind in WORDS:
                self.confirm(kind, times=3)
                self.confirm(kind, by="meera", times=3)
            self.teacher.collect()
            return self.teacher.train()

    return School()


def test_it_learns_and_a_manager_switches_it_on(school, world):
    version, told = school.good_term()
    assert version == 1 and "passed" in told
    learned = LearnedTypes(world.store, world.company, world.words)
    ask = (WORDS[ClaimType.WRONG], ClaimType.DAMAGED, ClaimType.WRONG)
    assert learned.settle(*ask) == (ClaimType.DAMAGED, 0.0)  # not in use yet
    school.versions.use(1, "meera")
    assert learned.settle(*ask)[0] is ClaimType.WRONG
    school.versions.use(None, "meera")
    assert learned.settle(*ask) == (ClaimType.DAMAGED, 0.0)


def test_it_may_only_side_with_one_of_the_two_answers(school, world):
    school.good_term()
    school.versions.use(1, "meera")
    learned = LearnedTypes(world.store, world.company, world.words)
    settled = learned.settle(WORDS[ClaimType.WRONG], ClaimType.DAMAGED, ClaimType.MISSING)
    assert settled == (ClaimType.DAMAGED, 0.0)


def test_false_feedback_fails_the_exam(school):
    kinds = list(WORDS)
    for n, kind in enumerate(kinds):
        for by in ("ravi", "meera"):
            school.confirm(kind, truth=kinds[(n + 1) % 3], by=by, times=3)
    assert school.teacher.collect() == 18
    version, told = school.teacher.train()
    assert version is None and "failed" in told and school.versions.all() == []


def test_a_worse_version_is_not_kept(school, world):
    school.good_term()
    school.versions.use(1, "meera")
    kinds = list(WORDS)
    for n, kind in enumerate(kinds):
        for by in ("ravi", "meera"):
            school.confirm(kind, truth=kinds[(n + 1) % 3], by=by, times=20)
    school.teacher.collect()
    assert school.teacher.train()[0] is None
    assert school.versions.active()[0] == 1


def test_one_reviewer_cannot_teach_alone(school):
    for kind in WORDS:
        school.confirm(kind, times=20)
    school.teacher.collect()
    assert school.teacher.train() == (None, "0 of 12 lessons so far")


def test_too_few_lessons_teach_nothing(school):
    school.confirm(ClaimType.DAMAGED, times=3)
    school.confirm(ClaimType.WRONG, by="meera", times=3)
    school.teacher.collect()
    assert school.teacher.train()[0] is None


def test_an_unconfirmed_decision_is_no_lesson(world):
    case_id = world.send(
        customer_id="C-02", order_id="DK-1005", text="My lamp gave me a shock"
    ).case_id
    meera = User("demokart", "meera", "manager", None, None)
    decide(world.office, meera, case_id, Action.REFUND)
    teacher = Teacher(world.store, world.company, world.words, EXAM)
    assert teacher.collect() == 0


def test_a_confirmed_decision_is_one_lesson_until_erased(world):
    case_id = world.send(
        customer_id="C-02", order_id="DK-1005", text="My lamp gave me a shock"
    ).case_id
    meera = User("demokart", "meera", "manager", None, None)
    decide(world.office, meera, case_id, Action.REFUND, confirmed=ClaimType.DEFECTIVE)
    teacher = Teacher(world.store, world.company, world.words, EXAM)
    assert teacher.collect() == 1 and teacher.collect() == 0
    assert len(teacher._chosen()) == 0  # one person's word
    world.store.erase_case(case_id)
    assert teacher.collect() == 0


def test_a_company_that_did_not_agree_teaches_nothing(school, world):
    rules = world.company.learning.model_copy(update={"allowed": False})
    company = world.company.model_copy(update={"learning": rules})
    school.confirm(ClaimType.DAMAGED)
    assert Teacher(world.store, company, world.words, EXAM).collect() == 0


def test_versions_belong_to_one_company(school, world):
    from adrian.storage.store import Store

    school.good_term()
    other = Versions(Store(world.store.engine, "nestly"))
    assert other.all() == []
    with pytest.raises(ValueError):
        other.use(1, "priya")


def test_lessons_hold_numbers_and_no_words(school, world):
    school.good_term()
    with world.store.engine.connect() as db:
        rows = db.exec_driver_sql("SELECT vector FROM lessons").fetchall()
    assert rows and not any(b"broken" in bytes(r[0]) for r in rows)


class Fixed:
    def __init__(self, answer):
        self.answer = answer

    def predict(self, text):
        return self.answer

    def label(self, text):
        return self.answer

    def settle(self, text, first, second):
        return self.answer


@pytest.mark.parametrize(
    ("tie", "expected"),
    [
        ((ClaimType.WRONG, 0.55), (ClaimType.WRONG, 0.60)),
        ((ClaimType.DAMAGED, 0.0), (ClaimType.DAMAGED, 0.0)),
    ],
)
def test_the_tie_breaker_is_asked_only_when_the_two_disagree(tie, expected):
    first = Fixed((ClaimType.DAMAGED, 0.9))
    assert TwoOpinions(first, Fixed(ClaimType.WRONG), 0.6, Fixed(tie)).predict("x") == expected
    agreed = TwoOpinions(first, Fixed(ClaimType.DAMAGED), 0.6, Fixed(tie)).predict("x")
    assert agreed == (ClaimType.DAMAGED, 0.9)


def test_the_exam_covers_every_type_equally():
    labels = [label for _, label in exam_claims()]
    assert set(labels) == {str(t) for t in ClaimType}
    assert len(set(np.unique(labels, return_counts=True)[1])) == 1
