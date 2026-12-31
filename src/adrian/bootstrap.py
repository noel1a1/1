"""Builds the real application from the config file."""

import logging
import os
from datetime import date
from pathlib import Path

import sqlalchemy as sa
import yaml
from fastapi import FastAPI

os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

from adrian.agent.graph import Adrian, Parts  # noqa: E402
from adrian.agent.planner import HybridPlanner  # noqa: E402
from adrian.agent.tools import AgentPlanner  # noqa: E402
from adrian.domain.models import ClaimType  # noqa: E402
from adrian.integrations.base import StoreAdapter  # noqa: E402
from adrian.integrations.demo_store import DemoStore  # noqa: E402
from adrian.integrations.shopify import ShopifyStore  # noqa: E402
from adrian.knowledge.meaning import Embedder  # noqa: E402
from adrian.knowledge.search import PolicySearch, TextEmbedder  # noqa: E402
from adrian.models.base import ClaimClassifier, SentimentModel  # noqa: E402
from adrian.models.bill import RapidBillReader  # noqa: E402
from adrian.models.fine_tuned import FineTunedClassifier, FineTunedSentiment  # noqa: E402
from adrian.models.learned_type import LearnedTypes, Teacher  # noqa: E402
from adrian.models.llama import new_fuse  # noqa: E402
from adrian.models.next_step import LearnedPlanner  # noqa: E402
from adrian.models.photo_copy import PhotoCopyFinder  # noqa: E402
from adrian.models.risk import XgbRisk  # noqa: E402
from adrian.models.small_type import MODEL_FILE, SmallClassifier  # noqa: E402
from adrian.models.speech import WhisperSpeech  # noqa: E402
from adrian.models.two_opinions import LlamaOpinion, NoClassifier, TwoOpinions  # noqa: E402
from adrian.models.vision import ClipPhotoModel  # noqa: E402
from adrian.service.api import create_api  # noqa: E402
from adrian.service.office import Office  # noqa: E402
from adrian.settings import (  # noqa: E402
    ROOT,
    Company,
    data_dir,
    database_url,
    load_companies,
    models_dir,
)
from adrian.storage.accounts import Accounts  # noqa: E402
from adrian.storage.progress import open_progress, open_shared_progress  # noqa: E402
from adrian.storage.tables import connect  # noqa: E402

log = logging.getLogger("adrian")
SENTIMENT_MODEL = "sentiment/seed-0"
CLAIM_MODEL = "claim-type/seed-0"  # best of three seeds on validation, see docs/PHASE_2.md


def claim_classifier(embedder: TextEmbedder, small: Path = MODEL_FILE) -> ClaimClassifier:
    try:
        return FineTunedClassifier(models_dir() / CLAIM_MODEL)
    except (OSError, ValueError):
        log.info("The fine-tuned classifier is not here, so the small one is used. See README.")
    try:
        return SmallClassifier(embedder, small)
    except (OSError, ValueError, KeyError) as error:  # every claim then goes to a person
        log.warning("No claim classifier could be loaded: %s", type(error).__name__)
        return NoClassifier()


class NoSentiment:
    """Stands in when the trained model is missing. Claims are then seen in order of age."""

    def negativity(self, text: str) -> float:
        raise RuntimeError("the trained sentiment model is missing")


def sentiment_model() -> SentimentModel:
    try:
        return FineTunedSentiment(models_dir() / SENTIMENT_MODEL)
    except (OSError, ValueError) as error:
        log.warning("Sentiment model is not ready, see README: %s", type(error).__name__)
        return NoSentiment()


def open_shop(company: Company) -> StoreAdapter:
    if company.shop.kind == "demo":
        return DemoStore(company.tenant_id, company.shop.orders)
    return ShopifyStore(
        company.tenant_id,
        company.shop.domain,
        os.environ.get("SHOPIFY_CLIENT_ID", ""),
        os.environ.get("SHOPIFY_CLIENT_SECRET", ""),
    )


def open_offices(engine: sa.Engine) -> dict[str, Office]:
    """Every company, without loading any model."""
    return {
        name: Office.open(company, engine, open_shop(company))
        for name, company in load_companies().items()
    }


def add_demo_users(accounts: Accounts) -> list[dict]:
    """The invented people of the demo. Set ADRIAN_DEMO=0 to leave them out."""
    if os.environ.get("ADRIAN_DEMO", "1") == "0":
        return []
    demo = yaml.safe_load((ROOT / "data" / "demo" / "users.yaml").read_text(encoding="utf-8"))
    for user in demo["users"]:
        accounts.add(password=demo["password"], **user)
    return [
        {"company": u["tenant_id"], "name": u["name"], "role": u["role"]}
        | {"password": demo["password"]}
        for u in demo["users"]
    ]


def open_api() -> FastAPI:
    engine = connect(database_url())
    accounts = Accounts(engine)
    return create_api(open_offices(engine), accounts, demo_accounts=add_demo_users(accounts))


def build_all(offices: dict[str, Office]) -> dict[str, Adrian]:
    """ADRIAN for each company. The heavy models are loaded once and shared."""
    url, first = database_url(), next(iter(offices.values())).company
    progress = (
        open_progress(data_dir() / "progress.db")
        if url.startswith("sqlite")
        else open_shared_progress(url)
    )
    photos = {k: v for o in offices.values() for k, v in o.shop.catalogue_photos().items()}
    embedder, vision = Embedder(), ClipPhotoModel(first.thresholds, photos)
    speech, bills, risk = WhisperSpeech(), RapidBillReader(), XgbRisk()
    trained, sentiment = claim_classifier(embedder), sentiment_model()
    fuse = new_fuse()  # there is one Ollama, so everything that uses it shares one breaker

    def one(office: Office) -> Adrian:
        company = office.company
        policies = PolicySearch(company.thresholds.policy_min_score, embedder)
        llama = AgentPlanner(
            company,
            lambda words, order: policies.search(ClaimType.OTHER, words, order),
            date.today,
            fuse,
        )
        return Adrian(
            Parts(
                company=company,
                store=office.store,
                shop=office.shop,
                control=office.control,
                speech=speech,
                classifier=TwoOpinions(
                    trained,
                    LlamaOpinion(company, fuse),
                    company.thresholds.claim_type_confidence,
                    LearnedTypes(office.store, company, embedder),
                ),
                teacher=Teacher(office.store, company, embedder),
                vision=vision,
                policies=policies,
                planner=HybridPlanner(company, llama, LearnedPlanner(company, embedder)),
                sentiment=sentiment,
                copies=PhotoCopyFinder(vision.vector, company.thresholds),
                bills=bills,
                risk=risk,
                progress=progress,
            )
        )

    try:
        AgentPlanner(first, None, date.today).warm_up()
    except Exception as error:  # the first messy claim will wait longer or go to a person
        log.warning("Llama did not start, is Ollama running? %s", type(error).__name__)
    return {name: one(office) for name, office in offices.items()}
