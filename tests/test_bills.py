"""Bills: finding the total, and what a bill may and may not do to a claim."""

import pytest

from adrian.domain.models import Action, Flag, Question
from adrian.models.bill import Piece, find_total, to_paise
from tests.conftest import make_photo


@pytest.mark.parametrize(
    ("text", "paise"),
    [
        ("₹1,299.00", 129900),
        ("Rs. 499", 49900),
        ("1,25,000", 12500000),
        ("₹12,34,567.00", 123456700),
        ("60.000", 6000000),
        ("INR 2 450", 245000),
        ("99.50", 9950),
        ("no number", None),
        ("9" * 30, None),
    ],
)
def test_amounts(text, paise):
    assert to_paise(text) == paise


def page(*lines):
    return [
        Piece(text, left * 100.0, row * 30.0, 20.0)
        for row, line in enumerate(lines)
        for left, text in enumerate(line)
    ]


@pytest.mark.parametrize(
    ("lines", "total"),
    [
        ([("Mug", "499.00"), ("Subtotal", "499.00"), ("Grand Total", "589.00")], 58900),
        ([("Total items", "3"), ("Total", "₹1,299")], 129900),
        ([("Mug", "499.00"), ("Total", "49.00")], None),  # misread: below its own item
        ([("Mug", "900.00"), ("Subtotal", "900.00"), ("Total", "810.00")], None),
        ([("TOTAL (Qty=4.00)240.00",)], 24000),
        ([("Mug", "499")], None),
        ([], None),
    ],
)
def test_finding_the_total(lines, total):
    assert find_total(page(*lines)) == total


def test_a_matching_bill_changes_nothing(world):
    world.send(bill=make_photo(9))
    assert world.shop.calls == [("refund", "DK-1001", 49900)]


@pytest.mark.parametrize("total", [100, 99_999_900])
def test_rule_02_a_different_bill_never_pays(world, total):
    world.bills.result = total
    assert world.send(bill=make_photo(9)).action is Action.ESCALATE
    assert world.shop.calls == []


@pytest.mark.parametrize("bill", [b"not a photo", make_photo(9)])
def test_rule_04_an_unreadable_bill_asks(world, bill):
    world.bills.result = None
    assert world.send(bill=bill).ruling.question is Question.CLEARER_BILL
    assert world.shop.calls == []


def test_rule_04_a_broken_reader_goes_to_a_person(world):
    world.bills.result = RuntimeError("down")
    result = world.send(bill=make_photo(9))
    assert result.action is Action.ESCALATE and Flag.MODEL_FAILURE in result.evidence.flags


def test_a_matching_bill_cannot_replace_a_photo(world):
    assert world.send(photo=None, bill=make_photo(9)).ruling.question is Question.PHOTO


def test_rule_10_the_bill_picture_is_not_kept(world):
    world.send(bill=make_photo(9))
    assert len(world.store.photos_of_other_orders("none")) == 1  # only the damage photo
