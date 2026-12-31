"""Small interfaces for every model, so each one can be swapped or faked in tests."""

from collections.abc import Callable, Sequence
from typing import NamedTuple, Protocol

from PIL import Image

from adrian.domain.models import ClaimType, Evidence, Order, PhotoCheck, Plan, RiskCheck, RiskFacts


class Transcript(NamedTuple):
    text: str
    language: str
    mean_logprob: float  # 0 is certain; more negative is less certain


class SpeechModel(Protocol):
    def transcribe(self, audio: bytes) -> Transcript: ...


class ClaimClassifier(Protocol):
    def predict(self, text: str) -> tuple[ClaimType, float]: ...


class SentimentModel(Protocol):
    def negativity(self, text: str) -> float: ...


class PhotoModel(Protocol):
    def check(self, photo: Image.Image, product: str) -> PhotoCheck: ...


class BillReader(Protocol):
    def total_paise(self, bill: Image.Image) -> int | None: ...


class RiskModel(Protocol):
    def check(self, facts: RiskFacts) -> RiskCheck: ...


class CopyFinder(Protocol):
    def describe(self, photo: Image.Image) -> bytes: ...

    def is_copy(
        self,
        photo: Image.Image,
        description: bytes,
        earlier: Sequence[tuple[str, bytes]],
        fetch: Callable[[str], Image.Image],
    ) -> bool: ...


class Planner(Protocol):
    def plan(self, evidence: Evidence, order: Order) -> Plan: ...
