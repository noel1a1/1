"""Loads and validates the company rules. A typo in the file stops the app at startup."""

import os
from datetime import date
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field

from adrian.domain.models import Category, ClaimType, Level

ROOT = Path(__file__).resolve().parents[2]


class Strict(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class Payouts(Strict):
    auto_limit_rupees: int = Field(ge=0)
    claim_types: tuple[str, ...]
    categories: tuple[Category, ...]


class Windows(Strict):
    damaged_days: int = Field(gt=0)
    damaged_days_perishable: int = Field(gt=0)
    damaged_days_earlier: int = Field(gt=0)
    earlier_until: date  # the last delivery day the earlier window applied to


class Thresholds(Strict):
    claim_type_confidence: float = Field(gt=0, le=1)
    damage_score: float = Field(gt=0, le=1)
    item_match_score: float = Field(gt=0, le=1)
    photo_min_side_px: int = Field(gt=0)
    photo_min_sharpness: float = Field(ge=0)
    photo_copy_shortlist: int = Field(gt=0)
    photo_copy_score: float = Field(gt=0, le=1)
    risk_score: float = Field(gt=0, le=1)
    speech_min_logprob: float = Field(lt=0)
    policy_min_score: float = Field(ge=0, le=1)


class Conversation(Strict):
    max_questions: int = Field(ge=0)


class Queue(Strict):
    overdue_hours: float = Field(gt=0)
    upset_score: float = Field(gt=0, le=1)


class Service(Strict):
    acknowledge_hours: int
    resolve_days: int


class Autonomy(Strict):
    start: dict[ClaimType, Level]
    limited_rupees: int = Field(ge=0)
    min_reviewed: int = Field(gt=0)
    max_wrong_rate: float = Field(gt=0, lt=1)
    drop_wrong_rate: float = Field(gt=0, lt=1)
    window: int = Field(gt=0)
    check_share: float = Field(ge=0, le=1)


class People(Strict):
    reviewer_limit_rupees: int = Field(ge=0)


class Privacy(Strict):
    notice_version: str
    keep_days: int = Field(gt=0)


class Shop(Strict):
    kind: Literal["demo", "shopify"] = "demo"
    orders: str = ""  # demo: a file in data/demo
    domain: str = ""  # shopify: the development store's myshopify.com address


class Learning(Strict):
    allowed: bool  # the company agreed in writing that its confirmed cases may teach ADRIAN
    min_lessons: int = Field(gt=0)
    min_per_type: int = Field(gt=0)
    max_share_per_person: float = Field(gt=0, le=1)
    min_exam_score: float = Field(gt=0, le=1)
    max_exam_drop: float = Field(ge=0, lt=1)
    tie_break_score: float = Field(gt=0, le=1)


class Monitoring(Strict):
    min_claims: int = Field(gt=0)
    max_seconds: float = Field(gt=0)
    max_wait_seconds: float = Field(gt=0)
    max_failure_share: float = Field(gt=0, le=1)
    max_shift: float = Field(gt=0)
    rupees_per_hour: float = Field(ge=0)


class LLM(Strict):
    model: str
    timeout_seconds: float = Field(gt=0)
    attempts: int = Field(ge=1, le=5)


class Company(Strict):
    tenant_id: str
    company_name: str
    automatic_actions: bool
    payouts: Payouts
    windows: Windows
    thresholds: Thresholds
    conversation: Conversation
    queue: Queue
    service: Service
    llm: LLM
    autonomy: Autonomy
    people: People
    privacy: Privacy
    shop: Shop
    learning: Learning
    monitoring: Monitoring


COMPANIES = ROOT / "config" / "companies"


def load_company(tenant_id: str = "demokart") -> Company:
    text = (COMPANIES / f"{tenant_id}.yaml").read_text(encoding="utf-8")
    company = Company.model_validate(yaml.safe_load(text))
    if company.tenant_id != tenant_id:
        raise ValueError(f"{tenant_id}.yaml is for {company.tenant_id}")
    return company


def load_companies() -> dict[str, Company]:
    return {p.stem: load_company(p.stem) for p in sorted(COMPANIES.glob("*.yaml"))}


def database_url() -> str:
    """PostgreSQL when ADRIAN_DATABASE_URL is set, otherwise one file on this computer."""
    return os.environ.get("ADRIAN_DATABASE_URL") or f"sqlite:///{data_dir() / 'adrian6.db'}"


def data_dir() -> Path:
    path = Path(os.environ.get("ADRIAN_DATA_DIR", ROOT / "var"))
    path.mkdir(parents=True, exist_ok=True)
    return path


def models_dir() -> Path:
    """Base and fine-tuned models: too large for Git."""
    return Path(os.environ.get("ADRIAN_MODELS_DIR", ROOT / "var" / "models"))
