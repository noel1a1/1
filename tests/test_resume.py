"""A crash at any step: the claim is finished later, paid at most once, and leaves no raw data."""

import logging
from datetime import timedelta

import pytest

from adrian.agent.graph import Adrian
from adrian.domain.models import Action
from adrian.storage.progress import open_progress

NOW = timedelta(0)


class PowerCut(BaseException):
    """Not an Exception, so nothing in ADRIAN can catch it and tidy up, as in a real crash."""


@pytest.fixture
def saved(world, tmp_path):
    world.progress = open_progress(tmp_path / "progress.db")
    return world


def crash_in(monkeypatch, step, after=False):
    real = getattr(Adrian, step)

    def cut(self, *args):
        if after:
            real(self, *args)
        raise PowerCut

    monkeypatch.setattr(Adrian, step, cut)


def restart(world, tmp_path):
    """A new process: new connection, new app."""
    world.progress = open_progress(tmp_path / "progress.db")
    return world.app()


def threads(world):
    return {s.config["configurable"]["thread_id"] for s in world.progress.list(None)}


@pytest.mark.parametrize("step", ["_plan", "_check", "_act", "_queue"])
def test_a_claim_is_finished_after_a_crash(saved, monkeypatch, tmp_path, step):
    with monkeypatch.context() as patch:
        crash_in(patch, step)
        with pytest.raises(PowerCut):
            saved.send()
    (result,) = restart(saved, tmp_path).finish_interrupted(NOW)
    assert result.action is Action.REFUND and "has been issued" in result.reply
    assert len(saved.shop.calls) == 1 and threads(saved) == set()
    assert saved.store.get_case(result.case_id, "C-01")["status"] == "closed"


def test_rule_07_a_crash_just_after_paying_does_not_pay_twice(saved, monkeypatch, tmp_path):
    with monkeypatch.context() as patch:
        crash_in(patch, "_act", after=True)
        with pytest.raises(PowerCut):
            saved.send()
    assert len(saved.shop.calls) == 1
    (result,) = restart(saved, tmp_path).finish_interrupted(NOW)
    assert len(saved.shop.calls) == 1
    assert result.action is Action.REFUND and result.succeeded


def test_a_crash_while_paying_goes_to_a_person(saved, monkeypatch, tmp_path):
    def cut(*args):
        saved.shop.calls.append("started")
        raise PowerCut

    with monkeypatch.context() as patch:
        patch.setattr(saved.shop, "refund", cut)
        with pytest.raises(PowerCut):
            saved.send()
    (result,) = restart(saved, tmp_path).finish_interrupted(NOW)
    assert result.action is Action.ESCALATE and saved.shop.calls == ["started"]


@pytest.mark.parametrize("step", ["_listen", "_understand"])
def test_a_crash_before_the_evidence_is_read_goes_to_a_person(saved, monkeypatch, tmp_path, step):
    with monkeypatch.context() as patch:
        crash_in(patch, step)
        with pytest.raises(PowerCut):
            saved.send()
    assert restart(saved, tmp_path).finish_interrupted(NOW) == []
    (case,) = saved.store.waiting_cases()
    assert case["order_id"] == "DK-1001" and saved.shop.calls == []


def test_a_claim_still_being_worked_on_is_left_alone(saved, monkeypatch, tmp_path):
    with monkeypatch.context() as patch:
        crash_in(patch, "_plan")
        with pytest.raises(PowerCut):
            saved.send()
    assert restart(saved, tmp_path).finish_interrupted() == []
    assert len(threads(saved)) == 1


def test_rule_10_raw_messages_and_files_are_never_saved(saved, monkeypatch, tmp_path):
    from tests.conftest import make_photo

    photo = make_photo(7)
    with monkeypatch.context() as patch:
        crash_in(patch, "_plan")
        with pytest.raises(PowerCut):
            saved.send("Mug broken, refund. Call me on 9876543210", photo=photo)
    saved.progress.conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")
    stored = (tmp_path / "progress.db").read_bytes()
    assert b"Mug broken" in stored
    assert b"9876543210" not in stored and photo[1000:1100] not in stored


def test_nothing_is_left_after_a_normal_claim(saved, caplog):
    with caplog.at_level(logging.WARNING):
        saved.send()
    assert threads(saved) == set()
    assert "msgpack" not in caplog.text


def test_a_conversation_continues_after_a_restart(saved, tmp_path):
    first = saved.send("My mug arrived broken", photo=None)
    restart(saved, tmp_path)
    second = saved.send("refund please", case_id=first.case_id)
    assert second.action is Action.REFUND and second.case_id == first.case_id
