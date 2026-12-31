"""A crash at any step: another worker finishes the claim, and it is paid at most once."""

import functools
import logging

import pytest

from adrian.agent.graph import Adrian
from adrian.service import intake
from adrian.service.worker import Worker
from adrian.storage.jobs import LEASE, MAX_ATTEMPTS, Jobs
from adrian.storage.progress import open_progress, open_shared_progress
from tests.conftest import make_photo


class PowerCut(BaseException):
    """Not an Exception, so nothing in ADRIAN can catch it and tidy up, as in a real crash."""


class Clock:
    now = 1_000_000.0

    def __call__(self):
        return self.now


@pytest.fixture
def desk(world, database, tmp_path):
    """The queue, with a clock the test controls."""

    def progress():
        if database.startswith("sqlite"):
            return open_progress(tmp_path / "progress.db")
        return open_shared_progress(database)

    class Desk:
        clock = Clock()
        jobs = Jobs(world.store.engine, clock)

        def send(self, text="My mug arrived broken, I want a refund", photo=True, **kw):
            world.jobs = self.jobs
            files = {"photo": make_photo(7)} if photo else {}
            return intake.receive(world.office, "C-01", "DK-1001", text, files, kw.get("case_id"))

        def worker(self):
            """A new process: new connection, new app."""
            world.progress = progress()
            return Worker(self.jobs, {"demokart": world.app()}, beat=1000)

        def crash(self, monkeypatch, step, after=False):
            real = getattr(Adrian, step)

            @functools.wraps(real)
            def cut(app, *args, **kw):
                if after:
                    real(app, *args, **kw)
                raise PowerCut

            with monkeypatch.context() as patch:
                patch.setattr(Adrian, step, cut)
                with pytest.raises(PowerCut):
                    self.worker().run_once()
            self.clock.now += LEASE + 1

    return Desk()


STEPS = ["_listen", "_understand", "_plan", "_check", "_act", "_queue", "_result"]


@pytest.mark.parametrize("after", [False, True])
@pytest.mark.parametrize("step", STEPS)
def test_a_crash_at_any_step_pays_once(world, desk, monkeypatch, step, after):
    case_id = desk.send()
    desk.crash(monkeypatch, step, after)
    assert desk.worker().run_once()
    assert len(world.shop.calls) == 1
    assert world.store.get_case(case_id, "C-01")["status"] == "closed"
    said = [m["text"] for m in world.store.messages_of(case_id) if m["sender"] == "adrian"]
    assert len(said) == 1 and "has been issued" in said[0]
    assert not desk.worker().run_once()


def test_finished_steps_are_not_repeated(world, desk, monkeypatch):
    desk.send()
    desk.crash(monkeypatch, "_plan")
    world.classifier.result = RuntimeError("must not be asked again")
    desk.worker().run_once()
    assert len(world.shop.calls) == 1


def test_a_crash_while_paying_goes_to_a_person(world, desk, monkeypatch):
    case_id = desk.send()

    def cut(*args):
        world.shop.calls.append("started")
        raise PowerCut

    with monkeypatch.context() as patch:
        patch.setattr(world.shop, "refund", cut)
        with pytest.raises(PowerCut):
            desk.worker().run_once()
    desk.clock.now += LEASE + 1
    desk.worker().run_once()
    assert world.shop.calls == ["started"]
    assert world.store.get_case(case_id, "C-01")["status"] == "with_person"


def test_a_job_that_keeps_failing_goes_to_a_person(world, desk, monkeypatch):
    case_id = desk.send()
    monkeypatch.setattr(Adrian, "_check", lambda *a: 1 / 0)
    for _ in range(MAX_ATTEMPTS):
        assert desk.worker().run_once()
        desk.clock.now += 100
    assert not desk.worker().run_once()
    (case,) = world.store.waiting_cases()
    assert case["case_id"] == case_id and "broken" in case["complaint"]
    assert "a person will review" in world.store.messages_of(case_id)[-1]["text"]
    assert desk.jobs.counts()["failed"] == 1 and world.shop.calls == []


def test_a_failed_job_waits_longer_each_time(desk, monkeypatch):
    desk.send()
    monkeypatch.setattr(Adrian, "_check", lambda *a: 1 / 0)
    worker = desk.worker()
    assert worker.run_once() and not worker.run_once()
    desk.clock.now += 3.1  # the first wait is at most 3 seconds
    assert worker.run_once()
    desk.clock.now += 1.9  # the second is at least 2
    assert not worker.run_once()


def test_a_live_worker_keeps_its_job(desk):
    desk.send()
    job = desk.jobs.take("one")
    desk.clock.now += LEASE - 1
    assert desk.jobs.renew(job)
    desk.clock.now += LEASE - 1
    assert desk.jobs.take("two") is None


def test_a_worker_that_lost_its_job_cannot_finish_it(desk):
    desk.send()
    job = desk.jobs.take("slow")
    desk.clock.now += LEASE + 1
    again = desk.jobs.take("fast")
    assert again.job_id == job.job_id and again.files == job.files
    assert not desk.jobs.renew(job) and not desk.jobs.done(job)
    assert desk.jobs.done(again)


def test_one_order_is_handled_by_one_worker_at_a_time(world, desk):
    case_id = desk.send()
    desk.send("And please hurry", photo=False, case_id=case_id)
    first = desk.jobs.take("one")
    assert desk.jobs.take("two") is None
    desk.jobs.done(first)
    assert desk.jobs.take("two") is not None


def test_rule_10_uploads_and_raw_words_do_not_stay(world, desk):
    case_id = desk.send("Mug broken, refund. Call me on 9876543210")
    waiting = desk.jobs.take("peek")
    assert waiting.files["photo"] and "9876543210" not in waiting.text
    desk.clock.now += LEASE + 1
    desk.worker().run_once()
    with world.store.engine.connect() as db:
        import sqlalchemy as sa

        assert db.execute(sa.text("SELECT count(*) FROM job_files")).scalar() == 0
        assert db.execute(sa.text("SELECT text FROM jobs")).scalar() == ""
    assert list(world.progress.list(None)) == []
    assert "9876543210" not in str(world.store.messages_of(case_id))


def test_progress_is_read_back_without_warnings(desk, monkeypatch, caplog):
    desk.send()
    with caplog.at_level(logging.WARNING):
        desk.crash(monkeypatch, "_act")
        desk.worker().run_once()
    assert "msgpack" not in caplog.text


def test_a_conversation_continues_after_a_restart(world, desk):
    case_id = desk.send("My mug arrived broken", photo=False)
    desk.worker().run_once()
    desk.send("refund please", case_id=case_id)
    desk.worker().run_once()
    assert len(world.shop.calls) == 1
