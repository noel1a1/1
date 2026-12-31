"""The web service from the outside: who may see and do what."""

import pytest
from starlette.testclient import TestClient

from adrian.domain.models import Action, ClaimType, Level
from adrian.integrations.demo_store import DemoStore
from adrian.service.api import create_api
from adrian.service.office import Office
from adrian.service.worker import Worker
from adrian.settings import load_company
from adrian.storage.accounts import Accounts
from tests.conftest import TODAY, make_photo

PASSWORD = "test-password"
PEOPLE = [
    ("demokart", "asha", "customer", "C-01"),
    ("demokart", "ben", "customer", "C-02"),
    ("demokart", "ravi", "reviewer", None),
    ("demokart", "meera", "manager", None),
    ("nestly", "nadia", "customer", "N-01"),
    ("nestly", "omar", "reviewer", None),
    ("nestly", "priya", "manager", None),
]


@pytest.fixture
def site(world, tmp_path):
    class Site:
        accounts = Accounts(world.store.engine)

        def __init__(self):
            for company, name, role, customer in PEOPLE:
                self.accounts.add(company, name, role, PASSWORD, customer)
            nestly = load_company("nestly")
            shop = DemoStore("nestly", nestly.shop.orders, TODAY)
            self.offices = {
                "demokart": world.office,
                "nestly": Office.open(nestly, world.store.engine, shop),
            }
            (tmp_path / "index.html").write_text("<script>1</script>", encoding="utf-8")
            self.api = create_api(self.offices, self.accounts, tmp_path)

        def visitor(self):
            return TestClient(self.api, headers={"X-ADRIAN": "1"})

        def sign_in(self, name, company="demokart"):
            client = self.visitor()
            form = {"company": company, "name": name, "password": PASSWORD}
            assert client.post("/api/sign-in", json=form).status_code == 200
            if client.get("/api/me").json()["role"] == "customer":
                client.post("/api/notice")
            return client

        def work(self):
            worker = Worker(world.jobs, {"demokart": world.app()})
            while worker.run_once():
                pass

        def claim(self, client, text="My mug arrived broken, I want a refund", photo=True, **kw):
            data = {"order_id": "DK-1001", "text": text} | kw
            files = {"photo": ("p.jpg", make_photo(5))} if photo else None
            answer = client.post("/api/claims", data=data, files=files)
            assert answer.status_code == 202, answer.text
            self.work()
            return answer.json()["case_id"]

    return Site()


# A claim from start to end
def test_a_customer_is_refunded(site, world):
    asha = site.sign_in("asha")
    case_id = site.claim(asha)
    seen = asha.get(f"/api/cases/{case_id}").json()
    assert seen["status"] == "closed" and not seen["busy"]
    assert "₹499 has been issued" in seen["messages"][-1]["text"]
    assert len(world.shop.calls) == 1


def test_a_recording_becomes_text(site):
    asha = site.sign_in("asha")
    files = {"audio": ("a.wav", b"RIFF0000WAVE"), "photo": ("p.jpg", make_photo(5))}
    answer = asha.post("/api/claims", data={"order_id": "DK-1001"}, files=files).json()
    site.work()
    said = asha.get(f"/api/cases/{answer['case_id']}").json()["messages"][0]
    assert "mug arrived broken" in said["text"] and said["attached"] == "audio,photo"


@pytest.mark.parametrize(
    ("data", "files", "status"),
    [
        ({"order_id": "DK-1001", "text": " "}, None, 409),
        ({"order_id": "DK-1001"}, {"photo": ("p.jpg", b"not a photo")}, 409),
        ({"order_id": "DK-1001"}, {"audio": ("a.exe", b"MZ....")}, 409),
        ({"order_id": "DK-1004", "text": "hello"}, None, 404),  # someone else's order
        ({"order_id": "nope", "text": "hello"}, None, 404),
    ],
)
def test_bad_messages_are_explained(site, data, files, status):
    answer = site.sign_in("asha").post("/api/claims", data=data, files=files)
    assert answer.status_code == status and answer.json()["detail"]


def test_the_notice_comes_first(site):
    client = site.visitor()
    form = {"company": "demokart", "name": "asha", "password": PASSWORD}
    client.post("/api/sign-in", json=form)
    assert "AI system" in client.get("/api/me").json()["notice"]
    refused = client.post("/api/claims", data={"order_id": "DK-1001", "text": "hi"})
    assert refused.status_code == 409
    client.post("/api/notice")
    assert client.get("/api/me").json()["notice"] is None


# Who may do what
STAFF_ONLY = ["/api/review/queue", "/api/review/cases/CASE-1", "/api/review/cases/CASE-1/photo"]


@pytest.mark.parametrize("path", ["/api/me", "/api/orders", "/api/my-data", *STAFF_ONLY])
def test_nothing_without_signing_in(site, path):
    assert site.visitor().get(path).status_code == 401


@pytest.mark.parametrize("path", [*STAFF_ONLY, "/api/manager"])
def test_customers_cannot_open_staff_pages(site, path):
    assert site.sign_in("asha").get(path).status_code == 403


def test_reviewers_cannot_act_as_managers(site):
    ravi = site.sign_in("ravi")
    assert ravi.get("/api/manager").status_code == 403
    assert ravi.put("/api/manager/stop", json={"stopped": True}).status_code == 403
    level = {"claim_type": "damaged", "direction": "down"}
    assert ravi.put("/api/manager/level", json=level).status_code == 403
    settle = ravi.post("/api/review/cases/X/settle", json={"went_through": False})
    assert settle.status_code == 403


def test_rule_08_customers_see_only_their_own(site):
    case_id = site.claim(site.sign_in("asha"))
    ben = site.sign_in("ben")
    assert ben.get(f"/api/cases/{case_id}").status_code == 404
    assert ben.get("/api/cases").json() == []
    other = ben.post("/api/claims", data={"order_id": "DK-1004", "text": "hi", "case_id": case_id})
    assert other.status_code == 404


def test_rule_08_companies_see_only_their_own(site):
    case_id = site.claim(site.sign_in("asha"), "The mug cut my hand, refund")
    omar, priya = site.sign_in("omar", "nestly"), site.sign_in("priya", "nestly")
    assert omar.get("/api/review/queue").json() == {"waiting": [], "checks": []}
    assert omar.get(f"/api/review/cases/{case_id}").status_code == 409
    assert omar.get(f"/api/review/cases/{case_id}/photo").status_code == 404
    refund = omar.post(f"/api/review/cases/{case_id}/decide", json={"action": "refund"})
    assert refund.status_code == 409
    assert priya.get("/api/manager").json()["cases"] == {}
    priya.put("/api/manager/stop", json={"stopped": True})
    assert not site.offices["demokart"].control.stopped()


def test_signing_in_is_limited_and_vague(site):
    form = {"company": "demokart", "name": "asha", "password": "wrong"}
    client = site.visitor()
    answers = [client.post("/api/sign-in", json=form) for _ in range(11)]
    unknown = client.post("/api/sign-in", json=form | {"name": "nobody"})
    assert [a.status_code for a in answers] == [401] * 10 + [429]
    assert unknown.json() == answers[0].json()


def test_signing_out_ends_the_session(site):
    asha = site.sign_in("asha")
    token = asha.cookies["adrian_session"]
    asha.post("/api/sign-out")
    assert site.accounts.who(token) is None


def test_other_websites_cannot_act_for_a_user(site):
    asha = site.sign_in("asha")
    asha.headers.pop("X-ADRIAN")
    assert asha.post("/api/claims", data={"order_id": "DK-1001", "text": "x"}).status_code == 403


def test_pages_carry_security_headers_and_stay_in_their_folder(site):
    client = site.visitor()
    page = client.get("/")
    assert page.status_code == 200 and "sha256-" in page.headers["content-security-policy"]
    assert "unsafe-inline" not in page.headers["content-security-policy"].split("style-src")[0]
    for path in ("/../pyproject.toml", "/%2e%2e/%2e%2e/pyproject.toml", "/api/none"):
        assert client.get(path).status_code == 404


def test_passwords_and_tokens_are_not_stored(site, world):
    token = site.sign_in("asha").cookies["adrian_session"]
    with world.store.engine.connect() as db:
        import sqlalchemy as sa

        kept = str(db.execute(sa.text("SELECT * FROM users")).all())
        kept += str(db.execute(sa.text("SELECT * FROM sessions")).all())
    assert PASSWORD not in kept and token not in kept


# Reviewers
def waiting_case(site, text="The mug arrived broken and cut my hand, refund"):
    return site.claim(site.sign_in("asha"), text)


def test_a_person_can_refund_once(site, world):
    case_id, ravi = waiting_case(site), site.sign_in("ravi")
    (row,) = ravi.get("/api/review/queue").json()["waiting"]
    assert row["case_id"] == case_id and row["why"] == "safety"
    path = f"/api/review/cases/{case_id}/decide"
    assert ravi.post(path, json={"action": "refund"}).status_code == 200
    assert ravi.post(path, json={"action": "refund"}).status_code == 409
    assert world.shop.calls == [("refund", "DK-1001", 49900)]
    told = site.sign_in("asha").get(f"/api/cases/{case_id}").json()["messages"][-1]
    assert told["sender"] == "person" and "₹499 has been issued" in told["text"]
    events = world.events(case_id)
    assert events.index("person_decision") < events.index("action_done")


def test_rule_07_a_person_cannot_pay_an_order_adrian_paid(site, world):
    site.claim(site.sign_in("asha"))
    second = waiting_case(site)
    answer = site.sign_in("ravi").post(
        f"/api/review/cases/{second}/decide", json={"action": "refund"}
    )
    assert answer.status_code == 409 and len(world.shop.calls) == 1


def test_rule_14_a_refusal_is_neutral_and_can_be_reopened(site, world):
    case_id, ravi = waiting_case(site), site.sign_in("ravi")
    path = f"/api/review/cases/{case_id}/decide"
    assert ravi.post(path, json={"action": "refuse", "reason": "fraud"}).status_code == 409
    told = ravi.post(path, json={"action": "refuse", "reason": "not_confirmed"}).json()["told"]
    assert not any(w in told.lower() for w in ("fraud", "fake", "suspic", "lie", "abuse"))
    again = site.claim(site.sign_in("asha"), "Please look again", photo=False, case_id=case_id)
    assert again == case_id
    assert [c["case_id"] for c in world.store.waiting_cases()] == [case_id]


def test_large_payouts_need_a_manager(site, world):
    ben = site.sign_in("ben")
    case_id = site.claim(ben, "Screen arrived cracked, refund", order_id="DK-1004")
    path, form = f"/api/review/cases/{case_id}/decide", {"action": "refund"}
    assert site.sign_in("ravi").post(path, json=form).status_code == 409
    assert site.sign_in("meera").post(path, json=form).status_code == 200
    assert world.shop.calls == [("refund", "DK-1004", 1899900)]


@pytest.mark.parametrize("went_through", [True, False])
def test_an_unconfirmed_payment_is_settled_by_a_manager(site, world, went_through):
    world.shop.error = TimeoutError()
    case_id = site.claim(site.sign_in("asha"))
    world.shop.error = None
    meera, path = site.sign_in("meera"), f"/api/review/cases/{case_id}"
    assert meera.post(f"{path}/decide", json={"action": "refund"}).status_code == 409
    meera.post(f"{path}/settle", json={"went_through": went_through})
    assert world.store.case(case_id)["status"] == ("closed" if went_through else "with_person")
    retry = meera.post(f"{path}/decide", json={"action": "refund"})
    assert retry.status_code == (409 if went_through else 200)


def test_a_person_can_write_to_the_customer(site):
    case_id = waiting_case(site)
    ravi = site.sign_in("ravi")
    ravi.post(f"/api/review/cases/{case_id}/message", json={"text": "Are you all right?"})
    shown = site.sign_in("asha").get(f"/api/cases/{case_id}").json()
    assert shown["messages"][-1]["text"] == "Are you all right?"
    assert shown["status"] == "with_person"


# Levels, shadow mode and the stop switch
def test_shadow_mode_decides_in_private(site, world):
    world.control.set_level(ClaimType.DAMAGED, Level.SHADOW, "test", "")
    case_id = site.claim(site.sign_in("asha"))
    assert world.shop.calls == []
    ravi = site.sign_in("ravi")
    before = ravi.get(f"/api/review/cases/{case_id}").json()
    assert before["proposal_hidden"] and before["proposed"] is None
    assert before["decision"] is None and "held" not in str(before["trail"])
    ravi.post(f"/api/review/cases/{case_id}/decide", json={"action": "replace"})
    after = ravi.get(f"/api/review/cases/{case_id}").json()
    assert after["proposed"] == "refund"
    (review,) = world.control.reviews()
    assert (review["proposed"], review["decided"], review["agreed"]) == ("refund", "replace", False)


def test_assist_shows_the_proposal(site, world):
    world.control.set_level(ClaimType.DAMAGED, Level.ASSIST, "test", "")
    case_id = site.claim(site.sign_in("asha"))
    shown = site.sign_in("ravi").get(f"/api/review/cases/{case_id}").json()
    assert shown["proposed"] == "refund" and world.shop.calls == []


def test_limited_pays_only_small_amounts(site, world):
    world.control.set_level(ClaimType.DAMAGED, Level.LIMITED, "test", "")
    asha = site.sign_in("asha")
    site.claim(asha)
    site.claim(asha, "The case is cracked, refund", order_id="DK-1002")
    assert world.shop.calls == [("refund", "DK-1001", 49900)]


def test_the_stop_switch_stops_payouts_at_once(site, world):
    meera = site.sign_in("meera")
    assert meera.put("/api/manager/stop", json={"stopped": True}).json() == {"stopped": True}
    case_id = site.claim(site.sign_in("asha"))
    assert world.shop.calls == [] and world.store.case(case_id)["status"] == "with_person"
    meera.put("/api/manager/stop", json={"stopped": False})
    assert world.events("system") == ["stop_switch", "stop_switch"]


def test_the_stop_switch_catches_a_claim_already_checked(site, world, monkeypatch):
    from adrian.agent.graph import Adrian

    real = Adrian._check

    def check_then_stop(app, state):
        ruling = real(app, state)
        world.control.set_stopped(True, "meera")
        return ruling

    monkeypatch.setattr(Adrian, "_check", check_then_stop)
    site.claim(site.sign_in("asha"))
    assert world.shop.calls == []


def test_moving_up_must_be_earned(site, world):
    world.control.set_level(ClaimType.DAMAGED, Level.ASSIST, "test", "")
    meera, up = site.sign_in("meera"), {"claim_type": "damaged", "direction": "up"}
    refused = meera.put("/api/manager/level", json=up)
    assert refused.status_code == 409 and "0 of 30" in refused.json()["detail"]
    for i in range(30):
        add_review(world, i, True)
    assert meera.put("/api/manager/level", json=up).json() == {"level": 2}
    # The record starts again after a change, so the next level needs new reviews.
    assert meera.put("/api/manager/level", json=up).status_code == 409


def add_review(world, i, agreed):
    world.control.add_review(
        case_id=f"R-{i}",
        kind="decision",
        claim_type="damaged",
        proposed="refund",
        decided="refund" if agreed else "refuse",
        agreed=agreed,
        by="test",
    )


def test_too_many_mistakes_lower_the_level(site, world, monkeypatch):
    monkeypatch.setattr("adrian.service.review.picked_for_check", lambda *_: True)
    asha, ravi = site.sign_in("asha"), site.sign_in("ravi")
    add_review(world, 0, False)
    case_id = site.claim(asha)
    (check,) = ravi.get("/api/review/queue").json()["checks"]
    assert check["case_id"] == case_id and check["decided"] == "refund"
    ravi.post(f"/api/review/cases/{case_id}/check", json={"right": False})
    assert world.control.level(ClaimType.DAMAGED) is Level.LIMITED
    assert ravi.get("/api/review/queue").json()["checks"] == []
    assert world.control.changed(ClaimType.DAMAGED)[1] == "ADRIAN"


def test_levels_never_allow_what_the_rules_refuse(company):
    """Every level gives the same answer as full, or hands the claim to a person."""
    from adrian.domain.models import Plan
    from adrian.rules.checker import check
    from tests.rules.test_checker_alone import GOOD, ORDER

    for action in Action:
        plan = Plan(action=action, policy_id="DMG-1")
        full = check(plan, GOOD, ORDER, company, TODAY, False)
        for level in Level:
            for stopped in (True, False):
                ruling = check(plan, GOOD, ORDER, company, TODAY, False, level, stopped)
                assert ruling == full or ruling.action is Action.ESCALATE


# Simulator
def test_the_simulator_changes_nothing(site, world):
    case_id = site.claim(site.sign_in("asha"))
    meera = site.sign_in("meera")
    audit = world.store.read_audit(case_id)
    same = meera.post("/api/manager/simulate", json={}).json()
    assert same["claims"] == 1 and same["moved"] == []
    stricter = meera.post("/api/manager/simulate", json={"auto_limit_rupees": 100}).json()
    (moved,) = stricter["moved"]
    assert (moved["before"], moved["after"]) == ("refund", "escalate")
    assert stricter["automatic_paise"] == {"before": 49900, "after": 0}
    assert world.store.read_audit(case_id) == audit and len(world.shop.calls) == 1


# Privacy
def test_customers_can_take_and_erase_their_data(site, world):
    asha = site.sign_in("asha")
    case_id = site.claim(asha, "My mug arrived broken, my dog Bruno is sad, refund")
    assert "Bruno" in asha.get("/api/my-data").text
    assert asha.delete("/api/my-data").json() == {"erased": 1}
    assert "Bruno" not in asha.get("/api/my-data").text
    with world.store.engine.connect() as db:
        from adrian.storage.tables import meta

        everything = "".join(str(db.execute(t.select()).all()) for t in meta.sorted_tables)
    assert "Bruno" not in everything
    assert "erased" in world.events(case_id)


def test_open_claims_are_not_erased(site):
    waiting_case(site)
    answer = site.sign_in("asha").delete("/api/my-data")
    assert answer.status_code == 409 and "open claim" in answer.json()["detail"]


def test_old_cases_are_emptied(site, world):
    from datetime import UTC, datetime, timedelta

    from adrian.service.privacy import remove_old

    case_id = site.claim(site.sign_in("asha"))
    assert remove_old(world.store, 180) == 0
    assert remove_old(world.store, 180, datetime.now(UTC) + timedelta(days=181)) == 1
    assert world.store.case(case_id)["complaint"] == ""


def test_an_erased_photo_does_not_break_later_claims(site, world):
    asha = site.sign_in("asha")
    site.claim(asha)
    asha.delete("/api/my-data")
    files = {"photo": ("p.jpg", make_photo(99))}
    data = {"order_id": "DK-1002", "text": "The case is cracked, refund"}
    asha.post("/api/claims", data=data, files=files)
    site.work()
    assert len(world.shop.calls) == 2


# Learning
def test_only_a_manager_chooses_what_was_learned(site):
    form = {"version": 1}
    assert site.sign_in("asha").put("/api/manager/learned", json=form).status_code == 403
    assert site.sign_in("ravi").put("/api/manager/learned", json=form).status_code == 403
    assert site.sign_in("meera").put("/api/manager/learned", json=form).status_code == 409
    off = site.sign_in("meera").put("/api/manager/learned", json={"version": None})
    assert off.status_code == 200


def test_a_reviewer_confirms_the_real_problem(site, world):
    case_id = site.claim(site.sign_in("asha"), "My mug broke and gave me an electric shock")
    form = {"action": "refund", "claim_type": "defective"}
    assert site.sign_in("ravi").post(f"/api/review/cases/{case_id}/decide", json=form).is_success
    assert world.control.reviews()[0]["confirmed_type"] == "defective"
