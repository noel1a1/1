"""Builds the real application from the config file."""

import logging
import os
from datetime import date

os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

from adrian.agent.graph import Adrian, Parts  # noqa: E402
from adrian.agent.planner import HybridPlanner  # noqa: E402
from adrian.agent.tools import AgentPlanner  # noqa: E402
from adrian.domain.models import ClaimType  # noqa: E402
from adrian.integrations.demo_store import DemoStore  # noqa: E402
from adrian.knowledge.meaning import Embedder  # noqa: E402
from adrian.knowledge.search import PolicySearch  # noqa: E402
from adrian.models.base import ClaimClassifier, SentimentModel  # noqa: E402
from adrian.models.bill import RapidBillReader  # noqa: E402
from adrian.models.fine_tuned import FineTunedClassifier, FineTunedSentiment  # noqa: E402
from adrian.models.next_step import LearnedPlanner  # noqa: E402
from adrian.models.photo_copy import PhotoCopyFinder  # noqa: E402
from adrian.models.risk import XgbRisk  # noqa: E402
from adrian.models.speech import WhisperSpeech  # noqa: E402
from adrian.models.two_opinions import LlamaOpinion, NoClassifier, TwoOpinions  # noqa: E402
from adrian.models.vision import ClipPhotoModel  # noqa: E402
from adrian.settings import Company, data_dir, load_company, models_dir  # noqa: E402
from adrian.storage.progress import open_progress  # noqa: E402
from adrian.storage.store import Store  # noqa: E402

log = logging.getLogger("adrian")
SENTIMENT_MODEL = "sentiment/seed-0"
CLAIM_MODEL = "claim-type/seed-0"  # best of three seeds on validation, see docs/PHASE_2.md


def claim_classifier(company: Company) -> ClaimClassifier:
    try:
        trained = FineTunedClassifier(models_dir() / CLAIM_MODEL)
    except (OSError, ValueError) as error:  # ADRIAN still runs; every claim goes to a person
        log.warning("Claim classifier is not ready, see README: %s", type(error).__name__)
        return NoClassifier()
    return TwoOpinions(trained, LlamaOpinion(company), company.thresholds.claim_type_confidence)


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


def build(database_url: str | None = None) -> Adrian:
    company = load_company()
    embedder = Embedder()
    policies = PolicySearch(company.thresholds.policy_min_score, embedder)
    llama = AgentPlanner(
        company, lambda words, order: policies.search(ClaimType.OTHER, words, order), date.today
    )
    try:
        llama.warm_up()
    except Exception as error:  # ADRIAN still runs; messy claims go to a person
        log.warning("Llama is not ready: %s", type(error).__name__)
    shop = DemoStore(company.tenant_id)
    vision = ClipPhotoModel(company.thresholds, shop.catalogue_photos())
    adrian = Adrian(
        Parts(
            company=company,
            store=Store(database_url or f"sqlite:///{data_dir() / 'adrian.db'}", company.tenant_id),
            shop=shop,
            speech=WhisperSpeech(),
            classifier=claim_classifier(company),
            vision=vision,
            policies=policies,
            planner=HybridPlanner(company, llama, LearnedPlanner(company, embedder)),
            sentiment=sentiment_model(),
            copies=PhotoCopyFinder(vision.vector, company.thresholds),
            bills=RapidBillReader(),
            risk=XgbRisk(),
            progress=open_progress(data_dir() / "progress.db"),
        )
    )
    finished = adrian.finish_interrupted()
    if finished:
        log.warning("Finished %d claims that a stop had cut short", len(finished))
    return adrian
