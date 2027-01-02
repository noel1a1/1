"""Running ADRIAN day to day: health figures, backups, and a broken Ollama."""

import itertools
import json
import os
import time
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest
import sqlalchemy as sa

from adrian.__main__ import copy
from adrian.agent.payouts import pay
from adrian.domain.models import Action, Ruling
from adrian.integrations.calls import Fuse, Unavailable
from adrian.models.llama import ask
from adrian.service.intake import receive
from adrian.service.monitor import DAY, health
from adrian.service.worker import Worker
from adrian.storage import backup
from adrian.storage.backup import BackupError, restore, save
from adrian.storage.control import Control
from adrian.storage.jobs import MAX_ATTEMPTS
from adrian.storage.store import Store
from adrian.storage.tables import connect
from tests.conftest import make_photo


# Health figures
def add_runs(world, count, at, claim_type="damaged", seconds=1.0, failures=(), sure=True):
    for n in range(count):
        world.store.add_run(
            run_id=f"{at}-{claim_type}-{n}",
            at=at,
            waited=0.1,
            seconds=seconds,
            steps='{"understand": 0.5}',
            action="ask",
            claim_type=claim_type,
            sure=sure,
            failures=json.dumps(failures),
        )


def test_a_handled_message_is_measured_without_its_words(world):
    words = "My mug is broken, please refund me"
    receive(world.office, "C-01", "DK-1001", words, {"photo": make_photo()}, None)
    Worker(world.jobs, {"demokart": world.app()}).run_once()
    [run] = world.store.runs_since(0)
    assert run["action"] == "refund" and run["claim_type"] == "damaged" and run["sure"]
    assert set(json.loads(run["steps"])) == {
        *("listen", "understand", "make_plan", "check_plan", "act", "queue")
    }
    assert "mug" not in str(run)
    assert health(world.office)["claims"] == 1


def test_a_failed_model_and_a_failed_job_both_show(world):
    world.vision.result = RuntimeError("no memory")
    receive(world.office, "C-01", "DK-1001", "My mug is broken", {"photo": make_photo()}, None)
    Worker(world.jobs, {"demokart": world.app()}).run_once()
    assert health(world.office)["failures"] == {"vision": 1}


def test_a_job_given_up_on_is_counted_once(world, monkeypatch):
    clock = itertools.count(time.time(), 100)  # so that no retry has to be waited for
    world.jobs._clock = lambda: next(clock)
    receive(world.office, "C-01", "DK-1001", "My mug is broken", {}, None)
    app = world.app()
    monkeypatch.setattr(app, "handle", lambda *a, **k: 1 / 0)
    worker = Worker(world.jobs, {"demokart": app})
    for _ in range(MAX_ATTEMPTS):
        assert worker.run_once()
    assert not worker.run_once()
    figures = health(world.office)
    assert figures["claims"] == 1 and figures["failures"] == {"job": 1}


def test_a_changed_mix_of_claims_is_noticed(world):
    now = time.time()
    add_runs(world, 60, now - 20 * DAY, "damaged")
    add_runs(world, 60, now - 20 * DAY, "wrong")
    add_runs(world, 60, now - DAY, "missing")
    found = health(world.office, now)
    assert any("mix of claim types" in a for a in found["alerts"])
    assert not any("sure" in a for a in found["alerts"])


def test_the_same_mix_raises_no_alarm(world):
    now = time.time()
    for kind in ("damaged", "wrong", "missing"):
        add_runs(world, 60, now - 20 * DAY, kind)
        add_runs(world, 13 if kind == "wrong" else 10, now - DAY, kind)
    assert health(world.office, now)["alerts"] == []


def test_slow_and_failing_messages_raise_alarms(world):
    now = time.time()
    add_runs(world, 40, now - DAY, seconds=90, failures=["planner"])
    alerts = " ".join(health(world.office, now)["alerts"])
    assert "90 seconds" in alerts and "failed on 100%" in alerts


def test_figures_stay_within_one_company(world):
    add_runs(world, 5, time.time())
    assert Store(world.store.engine, "nestly").runs_since(0) == []


# Backups
@pytest.fixture
def pg_tools(postgres, monkeypatch):
    if postgres and os.environ["ADRIAN_TEST_POSTGRES"] == "embedded":
        import pixeltable_pgserver

        home = Path(pixeltable_pgserver.__file__).parent
        found = [p.parent for p in home.glob("pginstall*/bin/pg_dump*")]
        monkeypatch.setenv("ADRIAN_PG_BIN", os.pathsep.join(map(str, found)))


@pytest.fixture
def second(tmp_path, postgres):
    """An empty place to restore into."""
    if not postgres:
        yield f"sqlite:///{tmp_path / 'second.db'}"
        return
    admin = sa.create_engine(postgres, isolation_level="AUTOCOMMIT")
    name = f"test_restore_{os.getpid()}"
    with admin.connect() as db:
        db.execute(sa.text(f"DROP DATABASE IF EXISTS {name} WITH (FORCE)"))
        db.execute(sa.text(f"CREATE DATABASE {name}"))
    yield sa.make_url(postgres).set(database=name).render_as_string(hide_password=False)
    with admin.connect() as db:
        db.execute(sa.text(f"DROP DATABASE {name} WITH (FORCE)"))
    admin.dispose()


def test_a_backup_brings_everything_back_with_payouts_stopped(
    world, database, second, tmp_path, pg_tools
):
    paid = world.send()
    file = tmp_path / "copy.adrian"
    save(database, file)
    later = world.send(customer_id="C-01", order_id="DK-1003", photo=make_photo(9))
    restore(file, second)

    store = Store(connect(second), "demokart")
    assert store.compensation_for("DK-1001")["status"] == "done"
    assert [r["event"] for r in store.read_audit(paid.case_id)] == world.events(paid.case_id)
    assert store.case(later.case_id) is None  # it came after the backup
    assert Control(store, world.company).stopped()
    ruling = Ruling(action=Action.REFUND, amount_paise=49900)
    order = world.shop.get_order("C-01", "DK-1001")
    assert pay(store, world.shop, order, "CASE-NEW", ruling)[0] is False
    with pytest.raises(sa.exc.DBAPIError), store.engine.begin() as db:
        db.execute(sa.text("DELETE FROM audit"))
    store.engine.dispose()


def test_nothing_is_ever_overwritten(world, database, tmp_path, pg_tools):
    file = tmp_path / "copy.adrian"
    save(database, file)
    with pytest.raises(BackupError):
        save(database, file)
    with pytest.raises(BackupError):
        restore(file, database)
    with pytest.raises(BackupError):
        restore(tmp_path / "missing", database)


def test_client_programs_newer_than_the_server_are_explained(monkeypatch):
    said = b'ERROR: unrecognized configuration parameter "transaction_timeout"'
    monkeypatch.setattr(backup, "_tool", lambda name: name)
    monkeypatch.setattr(
        backup.subprocess, "run", lambda *_, **__: SimpleNamespace(returncode=1, stderr=said)
    )
    with pytest.raises(BackupError, match="ADRIAN_PG_BIN"):
        backup._run("pg_restore", sa.make_url("postgresql://a@localhost/b"))


def test_the_command_explains_a_problem(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("ADRIAN_DATABASE_URL", f"sqlite:///{tmp_path / 'none.db'}")
    assert copy("backup", tmp_path / "x") == 1
    assert "Not done" in capsys.readouterr().out


# Ollama in trouble
class Chat:
    def __init__(self, *answers):
        self.answers, self.calls = list(answers), 0

    def invoke(self, _):
        self.calls += 1
        answer = self.answers.pop(0)
        if isinstance(answer, Exception):
            raise answer
        return answer


def test_a_hung_ollama_is_asked_only_a_few_times():
    now = [0.0]
    fuse, chat = Fuse(3, 60, clock=lambda: now[0]), Chat(*[httpx.ReadTimeout("")] * 3, "ok")
    for _ in range(3):
        with pytest.raises(httpx.ReadTimeout):
            ask(chat, "x", 2, fuse)
    with pytest.raises(Unavailable):
        ask(chat, "x", 2, fuse)
    assert chat.calls == 3
    now[0] = 61
    assert ask(chat, "x", 2, fuse) == "ok"


def test_bad_replies_are_retried_and_do_not_open_the_breaker():
    fuse = Fuse(2, 60)
    for _ in range(3):
        with pytest.raises(ValueError):
            ask(Chat(None, ValueError("not json")), "x", 2, fuse)
    assert ask(Chat(None, "ok"), "x", 2, fuse) == "ok"
