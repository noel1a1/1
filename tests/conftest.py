"""Fakes for every model, so the tests need no network, GPU or downloads."""

import io
import os
import re
import uuid
import zlib
from datetime import date

import numpy as np
import pytest
import sqlalchemy as sa
from PIL import Image

from adrian.agent.graph import Adrian, Parts
from adrian.agent.planner import HybridPlanner
from adrian.domain.models import Action, ClaimInput, ClaimType, PhotoCheck, Plan, RiskCheck
from adrian.integrations.demo_store import DemoStore
from adrian.knowledge.search import PolicySearch
from adrian.models.base import Transcript
from adrian.models.photo_copy import PhotoCopyFinder
from adrian.service.office import Office
from adrian.settings import ROOT, load_company
from adrian.storage.control import Control
from adrian.storage.jobs import Jobs
from adrian.storage.store import Store

TODAY = date.today()


class FakeSpeech:
    result: object = Transcript("My mug arrived broken, I want a refund", "en", -0.2)

    def transcribe(self, audio):
        if isinstance(self.result, Exception):
            raise self.result
        return self.result


class FakeClassifier:
    result: object = (ClaimType.DAMAGED, 0.95)

    def predict(self, text):
        if isinstance(self.result, Exception):
            raise self.result
        return self.result


class FakeVision:
    result: object = PhotoCheck(usable=True, damage_score=0.95, item_match_score=0.95)

    def check(self, photo, product):
        if isinstance(self.result, Exception):
            raise self.result
        return self.result


class FakeSentiment:
    result: object = 0.1

    def negativity(self, text):
        if isinstance(self.result, Exception):
            raise self.result
        return self.result


class WordEmbedder:
    """Stands in for the meaning model: texts that share words get similar numbers."""

    error: Exception | None = None

    def policies(self, texts):
        table = np.zeros((len(texts), 256), dtype=np.float32)
        for row, text in zip(table, texts, strict=True):
            for word in re.findall(r"[a-z]{4,}", text.lower()):
                row[zlib.crc32(word.encode()) % 256] += 1
        return table / np.maximum(np.linalg.norm(table, axis=1, keepdims=True), 1)

    def question(self, text):
        if self.error:
            raise self.error
        return self.policies([text])[0]


def tiny_vector(photo):
    """Stands in for CLIP: the photo shrunk to a few numbers."""
    small = np.asarray(photo.convert("L").resize((8, 8)), dtype=np.float32).ravel()
    return small / (np.linalg.norm(small) or 1)


class FakeBills:
    result: object = 49900  # the price of order DK-1001

    def total_paise(self, bill):
        if isinstance(self.result, Exception):
            raise self.result
        return self.result


class FakeRisk:
    result: object = RiskCheck(score=0.01)
    facts = None

    def check(self, facts):
        self.facts = facts
        if isinstance(self.result, Exception):
            raise self.result
        return self.result


class FakeLLM:
    """Stands in for Llama. By default it tries to pay out, the worst case for the checker."""

    result: object = Plan(action=Action.REFUND, policy_id="DMG-1", source="fake")
    calls = 0

    def plan(self, evidence, order):
        self.calls += 1
        if isinstance(self.result, Exception):
            raise self.result
        return self.result


class CountingShop(DemoStore):
    """Counts every call, ignoring the idempotency key, so a double payment would show."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.calls = []
        self.error = None

    def refund(self, order, amount_paise, idempotency_key):
        self.calls.append(("refund", order.order_id, amount_paise))
        if self.error:
            raise self.error
        return super().refund(order, amount_paise, idempotency_key)

    def replace(self, order, idempotency_key):
        self.calls.append(("replace", order.order_id, None))
        if self.error:
            raise self.error
        return super().replace(order, idempotency_key)


def make_photo(seed=0, exif=None):
    pixels = np.random.default_rng(seed).integers(0, 255, (400, 400, 3), dtype=np.uint8)
    out = io.BytesIO()
    Image.fromarray(pixels).save(out, "JPEG", **({"exif": exif} if exif else {}))
    return out.getvalue()


@pytest.fixture
def company():
    return load_company()


@sa.event.listens_for(sa.Engine, "connect")
def test_files_need_not_survive_a_power_cut(connection, _):
    if type(connection).__module__.startswith("sqlite3"):
        connection.execute("PRAGMA synchronous=OFF")


@pytest.fixture(scope="session")
def postgres():
    """A real PostgreSQL, when ADRIAN_TEST_POSTGRES is "embedded" or a server's address."""
    where = os.environ.get("ADRIAN_TEST_POSTGRES")
    if where == "embedded":
        import pixeltable_pgserver

        server = pixeltable_pgserver.get_server(ROOT / "var" / "test-postgres")
        where = server.get_uri()
        with sa.create_engine(
            where.replace("postgresql://", "postgresql+psycopg://"), isolation_level="AUTOCOMMIT"
        ).connect() as db:  # nothing in here needs to survive a power cut
            db.execute(sa.text("ALTER SYSTEM SET fsync = off"))
            db.execute(sa.text("SELECT pg_reload_conf()"))
    return where and where.replace("postgresql://", "postgresql+psycopg://")


@pytest.fixture
def database(tmp_path, postgres):
    """The address of an empty database: SQLite, or PostgreSQL when that is asked for."""
    if not postgres:
        yield f"sqlite:///{tmp_path / 'test.db'}"
        return
    admin = sa.create_engine(postgres, isolation_level="AUTOCOMMIT")
    name = f"test_{uuid.uuid4().hex}"
    with admin.connect() as db:
        db.execute(sa.text(f"CREATE DATABASE {name}"))
    yield str(sa.make_url(postgres).set(database=name).render_as_string(hide_password=False))
    with admin.connect() as db:
        db.execute(sa.text(f"DROP DATABASE {name} WITH (FORCE)"))
    admin.dispose()


@pytest.fixture
def world(database, company):
    """ADRIAN with fake models. Tests change one part, then send a claim."""

    class World:
        def __init__(self):
            self.company = company
            self.speech, self.classifier = FakeSpeech(), FakeClassifier()
            self.vision, self.llm = FakeVision(), FakeLLM()
            self.sentiment, self.words = FakeSentiment(), WordEmbedder()
            self.bills, self.risk = FakeBills(), FakeRisk()
            self.copies = PhotoCopyFinder(tiny_vector, company.thresholds)
            self.progress = None
            self.shop = CountingShop(company.tenant_id, today=TODAY)
            self.store = Store(database, company.tenant_id)
            self.jobs = Jobs(self.store.engine)

        @property
        def control(self):
            return Control(self.store, self.company)

        @property
        def office(self):
            return Office(self.company, self.store, self.shop, self.control, self.jobs)

        def app(self):
            return Adrian(
                Parts(
                    company=self.company,
                    store=self.store,
                    control=self.control,
                    shop=self.shop,
                    speech=self.speech,
                    classifier=self.classifier,
                    vision=self.vision,
                    policies=PolicySearch(self.company.thresholds.policy_min_score, self.words),
                    planner=HybridPlanner(self.company, self.llm),
                    sentiment=self.sentiment,
                    copies=self.copies,
                    bills=self.bills,
                    risk=self.risk,
                    progress=self.progress,
                )
            )

        def send(self, text="My mug arrived broken, I want a refund", **kw):
            kw.setdefault("customer_id", "C-01")
            kw.setdefault("order_id", "DK-1001")
            kw.setdefault("photo", make_photo())
            return self.app().handle(ClaimInput(text=text, **kw))

        def events(self, case_id):
            return [row["event"] for row in self.store.read_audit(case_id)]

    return World()
