from concurrent.futures import ThreadPoolExecutor

import pytest

from adrian.agent.graph import OrderNotFound
from adrian.domain.models import Action, ClaimInput, Flag
from adrian.privacy.redact import redact
from adrian.rules.screening import screen
from adrian.storage.store import Store
from adrian.storage.tables import meta
from tests.conftest import make_photo


# Rule 6: these always go to a person.
@pytest.mark.parametrize(
    ("text", "flag"),
    [
        ("The mug broke and cut my hand, refund", Flag.SAFETY),
        ("Charger se aag lag gayi, refund do", Flag.SAFETY),
        ("The kettle was broken and gets too hot to hold, refund", Flag.SAFETY),
        ("Charger is overheating and there were sparks, refund", Flag.SAFETY),
        ("मग टूटा और खून निकला, रिफंड चाहिए", Flag.SAFETY),
        ("Broken mug, refund or I call my lawyer", Flag.LEGAL),
        ("Mug toota hai, consumer forum jaunga, refund", Flag.LEGAL),
    ],
)
def test_rule_06_safety_and_legal(world, text, flag):
    result = world.send(text)
    assert result.action is Action.ESCALATE and flag in result.evidence.flags


def test_rule_06_over_limit(world):
    result = world.send(customer_id="C-02", order_id="DK-1004")
    assert result.action is Action.ESCALATE
    assert "above automatic limit" in result.ruling.reasons


def test_rule_06_a_reused_photo_goes_to_a_person(world):
    world.send()
    result = world.send(order_id="DK-1002")
    assert result.action is Action.ESCALATE and Flag.REUSED_PHOTO in result.evidence.flags
    assert len(world.shop.calls) == 1


def test_rule_06_a_new_case_cannot_escape_a_person(world):
    world.send("The broken mug cut my hand, refund")
    assert world.send("My mug arrived broken, I want a refund").action is Action.ESCALATE
    assert not world.shop.calls


# Rule 7: once per order.
def test_rule_07_repeat_request(world):
    world.send()
    result = world.send("Mug broken, send a replacement")
    assert result.action is Action.ESCALATE and len(world.shop.calls) == 1


def test_rule_07_simultaneous_requests(world):
    app = world.app()
    claims = [
        ClaimInput(
            customer_id="C-01",
            order_id="DK-1001",
            text="My mug arrived broken, I want a refund",
            photo=make_photo(seed),
        )
        for seed in range(12)
    ]
    with ThreadPoolExecutor(12) as pool:
        results = list(pool.map(app.handle, claims))
    assert sum(r.succeeded and r.action is Action.REFUND for r in results) == 1
    assert len(world.shop.calls) == 1


def test_rule_07_only_one_reservation_wins(world):
    with ThreadPoolExecutor(16) as pool:
        won = pool.map(
            lambda i: world.store.reserve_compensation("DK-1001", f"case-{i}", "refund", 1),
            range(40),
        )
    assert sum(won) == 1


def test_rule_07_an_unconfirmed_payment_is_not_retried(world):
    world.shop.error = TimeoutError()
    world.send()
    world.shop.error = None
    world.send()
    assert len(world.shop.calls) == 1


# Rule 8: isolation between customers, and between companies.
def test_rule_08_other_customers_order_looks_the_same_as_no_order(world):
    messages = []
    for order_id in ("DK-1004", "DK-9999"):
        with pytest.raises(OrderNotFound) as caught:
            world.send(order_id=order_id)
        messages.append(str(caught.value))
    assert messages[0] == messages[1]


def test_rule_08_other_customers_case_is_hidden(world):
    case_id = world.send(photo=None).case_id
    with pytest.raises(OrderNotFound):
        world.send(customer_id="C-02", order_id="DK-1005", case_id=case_id)


def test_rule_08_companies_are_separate(world):
    case_id = world.send().case_id
    other = Store(str(world.store.engine.url), "another-company")
    assert other.get_case(case_id, "C-01") is None
    assert other.list_cases() == [] and other.read_audit(case_id) == []
    assert other.compensation_for("DK-1001") is None


# Rule 9 (learning only from confirmed outcomes) is tested in Phase 6, when learning exists.


# Rule 10: contact and payment details are removed.
SECRETS = [
    "9876543210",
    "+91 98765 43210",
    "98765-43210",
    "asha.k@example.com",
    "asha@okbank",
    "4111 1111 1111 1111",
    "2345 6789 0123",
    "ABCDE1234F",
    "HDFC0001234",
    "९८७६५४३२१०",
]


@pytest.mark.parametrize("secret", SECRETS)
def test_rule_10_redaction(secret):
    assert redact(f"contact {secret} please").count("[") == 1
    assert secret not in redact(f"contact {secret} please")


def test_rule_10_ordinary_numbers_survive(world):
    text = "Order DK-1001 cost 499 rupees on 12 12 2026"
    assert redact(text) == text


def test_rule_10_nothing_secret_is_stored_or_sent_to_the_llm(world):
    secret = "9876543210"
    result = world.send(f"My mug arrived broken, refund, call {secret}")
    with world.store.engine.connect() as db:
        dump = "".join(str(db.execute(t.select()).all()) for t in meta.sorted_tables)
    assert secret not in dump and secret not in result.evidence.text


def test_rule_06_screens_do_not_fire_on_a_plain_complaint():
    assert screen("My mug arrived broken in two, I want a refund please") == frozenset()
