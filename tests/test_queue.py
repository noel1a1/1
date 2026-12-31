"""The order in which people see waiting claims."""

from datetime import UTC, datetime, timedelta

import pytest

from adrian import bootstrap
from adrian.agent.queue import queue_order, waiting
from adrian.storage.store import Store

NOW = datetime(2027, 1, 2, tzinfo=UTC)


def place(hours_ago=1, flags=(), negativity=0.0):
    created = (NOW - timedelta(hours=hours_ago)).isoformat()
    case = {"created_at": created, "flags": flags, "negativity": negativity}
    return queue_order(case, NOW, overdue_hours=24, upset=0.5)


def test_order_of_groups():
    ranked = [
        place(flags=["safety"]),
        place(flags=["legal"], negativity=1.0),
        place(hours_ago=30),
        place(negativity=0.9),
        place(hours_ago=5),
    ]
    assert ranked == sorted(ranked)


def test_oldest_first_among_equals():
    assert place(hours_ago=9, negativity=0.6) < place(hours_ago=2, negativity=0.99)


def test_a_calm_customer_is_not_left_behind():
    assert place(hours_ago=24) < place(hours_ago=23, negativity=1.0)


def test_no_score_counts_as_calm():
    assert place(negativity=None) == place(negativity=0.0)


ESCALATE = "let me talk to a person"


def test_claims_are_queued_with_a_reason(world):
    world.sentiment.result = 0.1
    calm = world.send(f"mug broken, {ESCALATE}", order_id="DK-1001").case_id
    world.sentiment.result = 0.9
    upset = world.send(f"mug broken, {ESCALATE}", order_id="DK-1002").case_id
    world.sentiment.result = 0.0
    shock = world.send("it gave me a shock", customer_id="C-02", order_id="DK-1005").case_id
    seen = [(c["case_id"], c["why"]) for c in waiting(world.store, world.company)]
    assert seen == [(shock, "safety"), (upset, "upset customer"), (calm, "in turn")]


def test_resolved_claims_are_not_queued(world):
    world.send()
    assert waiting(world.store, world.company) == []


@pytest.mark.parametrize("broken", ["sentiment", "queue"])
def test_a_failure_never_drops_a_claim_from_the_queue(world, monkeypatch, broken):
    def fail(*_):
        raise RuntimeError("down")

    if broken == "sentiment":
        world.sentiment.result = RuntimeError("down")
    else:
        monkeypatch.setattr(world.store, "put_in_queue", fail)
    case_id = world.send(f"mug broken, {ESCALATE}").case_id
    assert [c["case_id"] for c in waiting(world.store, world.company)] == [case_id]


def test_rule_08_another_company_sees_none_of_the_queue(world, tmp_path):
    world.send(f"mug broken, {ESCALATE}")
    assert Store(f"sqlite:///{tmp_path / 'test.db'}", "someone-else").waiting_cases() == []


def test_missing_sentiment_model_does_not_stop_the_app(tmp_path, monkeypatch):
    monkeypatch.setenv("ADRIAN_MODELS_DIR", str(tmp_path))
    with pytest.raises(RuntimeError):
        bootstrap.sentiment_model().negativity("x")
