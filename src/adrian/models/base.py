"""Small interfaces for every model, so each one can be swapped or faked in tests."""

from typing import NamedTuple, Protocol

from PIL import Image

from adrian.domain.models import ClaimType, Evidence, Order, PhotoCheck, Plan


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


class Planner(Protocol):
    def plan(self, evidence: Evidence, order: Order) -> Plan: ...
