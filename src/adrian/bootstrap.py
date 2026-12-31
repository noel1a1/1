"""Builds the real application from the config file."""

import logging
import os

os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

from adrian.agent.graph import Adrian, Parts  # noqa: E402
from adrian.agent.planner import HybridPlanner, LlamaPlanner  # noqa: E402
from adrian.integrations.demo_store import DemoStore  # noqa: E402
from adrian.knowledge.search import PolicySearch  # noqa: E402
from adrian.models.base import ClaimClassifier  # noqa: E402
from adrian.models.fine_tuned import FineTunedClassifier  # noqa: E402
from adrian.models.speech import WhisperSpeech  # noqa: E402
from adrian.models.two_opinions import LlamaOpinion, NoClassifier, TwoOpinions  # noqa: E402
from adrian.models.vision import ClipPhotoModel  # noqa: E402
from adrian.settings import Company, data_dir, load_company, models_dir  # noqa: E402
from adrian.storage.store import Store  # noqa: E402

log = logging.getLogger("adrian")
CLAIM_MODEL = "claim-type/seed-0"  # best of three seeds on validation, see docs/PHASE_2.md


def claim_classifier(company: Company) -> ClaimClassifier:
    try:
        trained = FineTunedClassifier(models_dir() / CLAIM_MODEL)
    except (OSError, ValueError) as error:  # ADRIAN still runs; every claim goes to a person
        log.warning("Claim classifier is not ready, see README: %s", type(error).__name__)
        return NoClassifier()
    return TwoOpinions(trained, LlamaOpinion(company), company.thresholds.claim_type_confidence)


def build(database_url: str | None = None) -> Adrian:
    company = load_company()
    llama = LlamaPlanner(company)
    try:
        llama.warm_up()
    except Exception as error:  # ADRIAN still runs; messy claims go to a person
        log.warning("Llama is not ready: %s", type(error).__name__)
    shop = DemoStore(company.tenant_id)
    products = [o.product for c in shop.customers() for o in shop.orders_for(c)]
    return Adrian(
        Parts(
            company=company,
            store=Store(database_url or f"sqlite:///{data_dir() / 'adrian.db'}", company.tenant_id),
            shop=shop,
            speech=WhisperSpeech(),
            classifier=claim_classifier(company),
            vision=ClipPhotoModel(company.thresholds, products),
            policies=PolicySearch(company.thresholds.policy_min_score),
            planner=HybridPlanner(company, llama),
        )
    )
