import io

import pytest
import sqlalchemy as sa
from PIL import Image

from adrian.domain.models import Action
from tests.conftest import make_photo


# Rule 11: replies state only what happened.
def test_rule_11_success_is_stated_once_it_happened(world):
    assert "refund of ₹499 has been issued" in world.send().reply


@pytest.mark.parametrize("text", ["My mug broke, refund", "Mug broken, replace it"])
def test_rule_11_failure_claims_nothing(world, text):
    world.shop.error = RuntimeError()
    reply = world.send(text).reply.lower()
    assert "has been issued" not in reply and "has been ordered" not in reply


# Rule 12: audit first, and append-only.
def test_rule_12_decision_is_logged_before_the_action(world):
    result = world.send()
    assert world.events(result.case_id) == ["decision", "action_done"]


def test_rule_12_no_audit_means_no_action(world, monkeypatch):
    def broken(*args, **kwargs):
        raise OSError("disk full")

    monkeypatch.setattr(world.store, "write_audit", broken)
    with pytest.raises(OSError):
        world.send()
    assert not world.shop.calls and world.store.compensation_for("DK-1001") is None


@pytest.mark.parametrize("statement", ["UPDATE audit SET event='x'", "DELETE FROM audit"])
def test_rule_12_audit_cannot_be_changed(world, statement):
    world.send()
    with (
        pytest.raises(sa.exc.DatabaseError, match="append-only"),
        world.store.engine.begin() as db,
    ):
        db.execute(sa.text(statement))


# Rule 13: customers know it is an AI and can reach a person.
def test_rule_13_every_reply_says_ai_and_offers_a_person(world):
    replies = [
        world.send(photo=None).reply,
        world.send().reply,
        world.send().reply,
        world.send(order_id="DK-1003", photo=make_photo(5)).reply,
    ]
    for reply in replies:
        assert "AI assistant" in reply and "talk to a person" in reply


@pytest.mark.parametrize(
    "text", ["talk to a person", "Mug broken, let me speak to a manager", "kisi se baat karao"]
)
def test_rule_13_asking_for_a_person_works(world, text):
    assert world.send(text).action is Action.ESCALATE
    assert not world.shop.calls


# Rule 14: neutral wording.
def test_rule_14_a_fraud_signal_is_never_an_accusation(world):
    world.send()
    reused = world.send(order_id="DK-1002").reply.lower()
    for word in ("fraud", "fake", "suspicious", "reused", "duplicate", "dishonest", "stolen"):
        assert word not in reused
    ordinary = world.send(customer_id="C-02", order_id="DK-1004", photo=make_photo(3)).reply
    assert "A person will review this" in ordinary and "a person will review this" in reused


# Rule 15: no real payments.
def test_rule_15_a_non_simulated_store_is_refused(world):
    world.shop.simulated = False
    assert world.send().action is Action.ESCALATE
    assert not world.shop.calls


# Section 6: photo metadata.
def test_photo_location_is_removed(world):
    exif = Image.Exif()
    exif[0x010F] = "PhoneMaker"
    exif.get_ifd(0x8825)[1] = "N"
    photo = make_photo(exif=exif.tobytes())
    with Image.open(io.BytesIO(photo)) as before:
        assert len(before.getexif())
    world.send(photo=photo)
    with world.store.engine.connect() as db:
        saved = db.execute(sa.text("SELECT jpeg FROM photos")).scalar()
    with Image.open(io.BytesIO(saved)) as after:
        assert not len(after.getexif())
