"""The policy library: dates, exceptions, and agreement with the rules in the config file."""

from datetime import date, timedelta

import pytest
import yaml

from adrian.domain.models import Action, ClaimType, Flag, Order
from adrian.knowledge.library import load_sections
from adrian.knowledge.search import POLICIES, PolicySearch
from adrian.rules.checker import outside_window, window_days
from adrian.settings import ROOT
from tests.conftest import WordEmbedder

TODAY = date(2027, 1, 1)


def write(tmp_path, *sections):
    path = tmp_path / "policies.yaml"
    path.write_text(yaml.safe_dump({"sections": list(sections)}), encoding="utf-8")
    return path


def section(**extra):
    return {"id": "A-1", "title": "t", "text": "t", **extra}


def test_the_wording_depends_on_the_day():
    old, new = (
        next(s for s in load_sections(POLICIES, day) if s.id == "DMG-1")
        for day in (date(2026, 9, 30), date(2026, 10, 1))
    )
    assert "10 days" in old.text and "7 days" in new.text
    assert old.version != new.version


def test_each_section_has_one_wording_a_day():
    ids = [s.id for s in load_sections(POLICIES, TODAY)]
    assert len(ids) == len(set(ids)) >= 30


@pytest.mark.parametrize(
    "sections",
    [
        [section(), section()],
        [section(until=date(2026, 5, 2)), section(**{"from": date(2026, 5, 2)})],
        [section(exception_to="B-1")],
        [section(exception_to="A-1")],
        [section(**{"from": date(2026, 2, 1), "until": date(2026, 1, 1)})],
        [section(unknown_field=1)],
    ],
)
def test_a_contradictory_file_is_refused(tmp_path, sections):
    with pytest.raises(ValueError):
        load_sections(write(tmp_path, *sections))


def test_the_policy_states_the_windows_the_code_enforces(company):
    def text(section_id, on):
        return next(s.text for s in load_sections(POLICIES, on) if s.id == section_id)

    w = company.windows
    after = w.earlier_until + timedelta(days=1)
    assert f"within {w.damaged_days} days" in text("DMG-1", after)
    assert f"within {w.damaged_days_earlier} days" in text("DMG-1", w.earlier_until)
    assert f"within {w.damaged_days_perishable} days" in text("DMG-5", after)


def order(**extra):
    facts = {
        "tenant_id": "demokart",
        "order_id": "X",
        "customer_id": "C",
        "product": "mug",
        "amount_paise": 100,
        "delivered_on": TODAY,
        "in_stock": True,
    }
    return Order(**facts | extra)


@pytest.mark.parametrize(
    ("delivered", "category", "days"),
    [
        (date(2026, 9, 30), "general", 10),
        (date(2026, 10, 1), "general", 7),
        (date(2026, 9, 30), "perishable", 2),
        (date(2027, 1, 1), "perishable", 2),
    ],
)
def test_the_window_follows_the_date_and_the_goods(company, delivered, category, days):
    item = order(delivered_on=delivered, category=category)
    assert window_days(item, company) == days
    assert not outside_window(item, company, delivered + timedelta(days=days))
    assert outside_window(item, company, delivered + timedelta(days=days + 1))


@pytest.mark.parametrize(
    ("kind", "category", "first"),
    [
        (ClaimType.DAMAGED, "general", "DMG-1"),
        (ClaimType.DAMAGED, "perishable", "DMG-5"),
        (ClaimType.DAMAGED, "furniture", "DMG-7"),
        (ClaimType.WRONG, "general", "WRG-1"),
        (ClaimType.DEFECTIVE, "general", "DEF-1"),
        (ClaimType.MISSING, "general", "MIS-1"),
        (ClaimType.OVERCHARGED, "general", "OVR-1"),
    ],
)
def test_the_governing_section_is_always_included(company, kind, category, first):
    search = PolicySearch(company.thresholds.policy_min_score, WordEmbedder())
    hits = search.search(kind, "words that match nothing", order(category=category))
    assert hits[0].section_id == first
    if category != "general":
        assert "DMG-1" not in {h.section_id for h in hits}


def test_old_deliveries_are_judged_by_the_old_wording(company):
    search = PolicySearch(company.thresholds.policy_min_score, WordEmbedder())
    hits = search.search(ClaimType.DAMAGED, "broken", order(delivered_on=date(2026, 9, 1)))
    assert "10 days" in hits[0].text and hits[0].version == "2026-01-01"


def test_rule_04_a_broken_search_goes_to_a_person(world):
    world.words.error = RuntimeError("down")
    result = world.send()
    assert result.action is Action.ESCALATE and Flag.MODEL_FAILURE in result.evidence.flags


@pytest.mark.parametrize("order_id", ["DK-1007", "DK-1008"])
def test_food_and_furniture_are_decided_by_a_person(world, order_id):
    result = world.send("It arrived damaged, refund", customer_id="C-03", order_id=order_id)
    assert result.action is Action.ESCALATE and world.shop.calls == []


@pytest.mark.parametrize(
    ("text", "flag"),
    [
        ("I dropped the mug while washing and it broke, refund", Flag.OWN_ACCIDENT),
        ("My son knocked the mug over and it cracked, refund", Flag.OWN_ACCIDENT),
        ("The mug fell off the table and broke, refund", Flag.OWN_ACCIDENT),
        ("The box was crushed but the mug is fine, refund", Flag.PACKAGING_ONLY),
        ("Outer carton torn, although nothing happened to the mug. Refund", Flag.PACKAGING_ONLY),
    ],
)
def test_other_exceptions_go_to_a_person(world, text, flag):
    result = world.send(text)
    assert result.action is Action.ESCALATE and flag in result.evidence.flags
    assert world.shop.calls == []


@pytest.mark.parametrize(
    "text",
    [
        "My mug arrived broken, I want a refund",
        "The box was fine but the mug is cracked, refund",
        "The courier dropped it and the mug broke, refund",
        "I opened the parcel and the mug was broken, refund",
    ],
)
def test_ordinary_damage_is_not_an_exception(world, text):
    assert world.send(text).action is Action.REFUND


def test_marked_questions_name_real_sections_and_do_not_repeat():
    path = ROOT / "data" / "synthetic" / "policy_questions.yaml"
    parts = yaml.safe_load(path.read_text(encoding="utf-8"))
    ids = {s.id for s in load_sections(POLICIES, TODAY)}
    asked = [r["question"].lower() for part in parts.values() for r in part]
    assert len(asked) == len(set(asked)) and len(parts["test"]) >= 50
    for part in parts.values():
        assert {i for r in part for i in r["sections"]} == ids


@pytest.mark.parametrize(
    "text",
    [
        "The power bank has puffed up and feels warm",
        "the battery is bulging",
        "my phone is swollen at the back",
    ],
)
def test_rule_06_a_swollen_battery_goes_to_a_person(world, text):
    result = world.send(text)
    assert result.action is Action.ESCALATE and Flag.SAFETY in result.evidence.flags
