"""The policy library: dates, exceptions, and agreement with the rules in the config file."""

from datetime import date

import pytest
import yaml

from adrian.domain.models import Action, ClaimType, Flag
from adrian.knowledge.library import load_sections
from adrian.knowledge.search import PolicySearch
from adrian.settings import ROOT

FOLDER = ROOT / "config" / "policies"
DRAFT = FOLDER / "demokart_v2.yaml"
TODAY = date(2027, 1, 1)


def write(tmp_path, *sections):
    path = tmp_path / "policies.yaml"
    path.write_text(yaml.safe_dump({"sections": list(sections)}), encoding="utf-8")
    return path


def section(**extra):
    return {"id": "A-1", "title": "t", "text": "t", **extra}


def test_the_wording_depends_on_the_day():
    old, new = (
        next(s for s in load_sections(DRAFT, day) if s.id == "DMG-1")
        for day in (date(2026, 9, 30), date(2026, 10, 1))
    )
    assert "10 days" in old.text and "7 days" in new.text
    assert old.version != new.version


def test_each_section_has_one_wording_a_day():
    ids = [s.id for s in load_sections(DRAFT, TODAY)]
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


@pytest.mark.parametrize("name", ["demokart_v1.yaml", "demokart_v2.yaml"])
def test_the_policy_states_the_window_the_code_enforces(company, name):
    text = next(s.text for s in load_sections(FOLDER / name, TODAY) if s.id == "DMG-1")
    assert f"within {company.windows.damaged_days} days" in text


def test_the_app_does_not_quote_the_draft_yet(company):
    app = PolicySearch(company.thresholds.policy_min_score)
    assert app.version == "2027-01"
    hits = app.search(ClaimType.DAMAGED, "the mangoes were rotten")
    assert "DMG-5" not in {h.section_id for h in hits}


def test_marked_questions_name_real_sections_and_do_not_repeat():
    path = ROOT / "data" / "synthetic" / "policy_questions.yaml"
    parts = yaml.safe_load(path.read_text(encoding="utf-8"))
    ids = {s.id for s in load_sections(DRAFT, TODAY)}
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
