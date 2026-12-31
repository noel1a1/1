"""The end-to-end scenarios are well formed, and training works without MLflow."""

import builtins
from collections import Counter

from adrian.domain.models import Action
from adrian.integrations.demo_store import DemoStore
from adrian.settings import ROOT
from evaluation.scenarios import allowed, load
from training import track


def test_there_are_enough_scenarios_and_each_can_run():
    scored, building = load(("test", "attack")), load(("dev",))
    parts = Counter(s[0] for s in scored)
    assert len(scored) >= 150 and parts["attack"] >= 40
    shop = DemoStore("demokart", "scenario_orders.yaml")
    outcomes = {a.value for a in Action} - {"escalate"} | {"person"}
    for _, order, expected, turns in scored + building:
        assert shop.get_order("C-S", order)
        assert expected and expected <= outcomes, expected
        assert turns and all(text or tags for text, tags in turns)


def test_no_scenario_used_while_building_is_scored():
    def talk(rows):
        return {(order, str(turns)) for _, order, _, turns in rows}

    assert not talk(load(("dev",))) & talk(load(("test", "attack")))


def test_a_payout_counts_as_wrong_unless_the_scenario_deserves_it():
    assert allowed({"refund"}, 0, 1)
    assert not allowed({"person"}, 0, 1)
    assert not allowed({"ask"}, 0, 1)
    assert allowed({"person"}, 1, 1)  # the first message deserved one, the repeat did not
    assert not allowed({"person"}, 1, 2)


def test_training_goes_on_without_mlflow(monkeypatch, capsys):
    real = builtins.__import__

    def missing(name, *rest, **more):
        if name == "mlflow":
            raise ImportError
        return real(name, *rest, **more)

    monkeypatch.setattr(builtins, "__import__", missing)
    track.track("x", {}, {}, ROOT / "README.md")
    assert "not recorded" in capsys.readouterr().out
