"""Loads and validates the company rules. A typo in the file stops the app at startup."""

import os
from datetime import date
from pathlib import Path

import yaml
from pydantic import BaseModel, ConfigDict, Field

from adrian.domain.models import Category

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


def load_company(path: Path | None = None) -> Company:
    path = path or ROOT / "config" / "company.yaml"
    return Company.model_validate(yaml.safe_load(path.read_text(encoding="utf-8")))


def data_dir() -> Path:
    path = Path(os.environ.get("ADRIAN_DATA_DIR", ROOT / "var"))
    path.mkdir(parents=True, exist_ok=True)
    return path


def models_dir() -> Path:
    """Base and fine-tuned models: too large for Git."""
    return Path(os.environ.get("ADRIAN_MODELS_DIR", ROOT / "var" / "models"))
