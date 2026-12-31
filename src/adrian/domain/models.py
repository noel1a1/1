"""The shared vocabulary. Every part of ADRIAN talks in these types."""

from datetime import date, datetime
from enum import IntEnum, StrEnum

from pydantic import BaseModel, ConfigDict, Field


class Frozen(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class ClaimType(StrEnum):
    DAMAGED = "damaged"
    WRONG = "wrong"
    DEFECTIVE = "defective"
    MISSING = "missing"
    OVERCHARGED = "overcharged"
    OTHER = "other"


class Action(StrEnum):
    ASK = "ask"
    REFUND = "refund"
    REPLACE = "replace"
    REFUSE = "refuse"
    ESCALATE = "escalate"
    ANSWER = "answer"  # quotes a policy section word for word


class Category(StrEnum):
    """Goods with their own rules. See the exceptions in config/policies."""

    GENERAL = "general"
    PERISHABLE = "perishable"
    FURNITURE = "furniture"
    PERSONAL_CARE = "personal_care"


class Level(IntEnum):
    """How far ADRIAN may act alone. See rules/autonomy.py."""

    SHADOW = 0
    ASSIST = 1
    LIMITED = 2
    FULL = 3


class Question(StrEnum):
    """Questions are chosen from this list, so an LLM never writes to a customer."""

    PHOTO = "photo"
    CLEARER_PHOTO = "clearer_photo"
    DESCRIBE = "describe"
    CLEARER_BILL = "clearer_bill"
    REFUND_OR_REPLACE = "refund_or_replace"
    CONFIRM_SPEECH = "confirm_speech"
    PHOTO_RECEIVED = "photo_received"
    SIMPLE_CHECKS = "simple_checks"
    WHAT_IS_MISSING = "what_is_missing"
    BILL = "bill"


class Flag(StrEnum):
    SAFETY = "safety"
    LEGAL = "legal"
    WANTS_PERSON = "wants_person"
    INJECTION = "injection"
    REUSED_PHOTO = "reused_photo"
    MODEL_FAILURE = "model_failure"
    OWN_ACCIDENT = "own_accident"
    PACKAGING_ONLY = "packaging_only"


class Order(Frozen):
    tenant_id: str
    order_id: str
    customer_id: str
    product: str
    amount_paise: int = Field(gt=0)
    delivered_on: date | None
    in_stock: bool
    category: Category = Category.GENERAL


class PolicyHit(Frozen):
    section_id: str
    title: str
    text: str
    score: float
    version: str


class PhotoCheck(Frozen):
    usable: bool
    damage_score: float = Field(ge=0, le=1)
    item_match_score: float = Field(ge=0, le=1)


class BillCheck(Frozen):
    """What a customer's bill says. It can hold a payout back but never cause or change one."""

    total_paise: int | None  # None when it could not be read
    matches_order: bool


class RiskFacts(Frozen):
    """Records and photo scores only. Mood, wording, language and voice are left out on purpose."""

    earlier_claims: int = Field(ge=0)
    claim_share: float | None = Field(default=None, ge=0, le=1)  # None for a first order
    amount_rupees: float = Field(gt=0)
    days_since_delivery: int | None = None
    damage_score: float | None = None
    item_match_score: float | None = None
    bill_differs: bool = False


class RiskCheck(Frozen):
    """For reviewers only. A high score is a reason to look, never an accusation (rule 14)."""

    score: float = Field(ge=0, le=1)
    reasons: tuple[str, ...] = ()


class Evidence(Frozen):
    """Everything the models reported about one claim."""

    text: str
    latest: str = ""  # the newest message only
    claim_type: ClaimType
    claim_confidence: float = Field(ge=0, le=1)
    preference: Action | None = None  # REFUND, REPLACE or not stated
    photo: PhotoCheck | None = None
    bill: BillCheck | None = None
    risk: RiskCheck | None = None
    policies: tuple[PolicyHit, ...] = ()
    flags: frozenset[Flag] = frozenset()
    speech_unclear: bool = False
    questions_asked: int = 0  # on this order, across all of its cases
    asked: frozenset[Question] = frozenset()  # in this case


class Plan(Frozen):
    """A proposal. It has no amount field on purpose: amounts come from the order."""

    action: Action
    policy_id: str | None = None
    question: Question | None = None
    reason: str = Field(default="", max_length=400)
    source: str = "code"


class Ruling(Frozen):
    """What plain code allows. Only this can lead to an action."""

    action: Action
    amount_paise: int = 0
    policy_id: str | None = None
    question: Question | None = None
    reasons: tuple[str, ...] = ()
    # What the rules would have allowed, when only the level or the stop switch held it back.
    held: Action | None = None


class ClaimInput(BaseModel):
    customer_id: str
    order_id: str
    text: str = ""
    photo: bytes | None = None
    audio: bytes | None = None
    bill: bytes | None = None
    case_id: str | None = None  # set when answering a question


class ClaimResult(Frozen):
    case_id: str
    action: Action
    succeeded: bool
    reply: str
    evidence: Evidence | None = None
    plan: Plan | None = None
    ruling: Ruling | None = None
    transcript: str = ""
    created_at: datetime
    seconds: dict[str, float] = {}  # how long each step took
    failures: tuple[str, ...] = ()
