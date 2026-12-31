"""Two different models must name the same claim type before ADRIAN counts itself sure.

DistilBERT is often wrong while very confident, so its own score is a poor warning sign. It and
Llama tend to make different mistakes, so their agreement is a better one.
"""

import httpx
from langchain_ollama import ChatOllama
from pydantic import BaseModel

from adrian.domain.models import ClaimType
from adrian.models.base import ClaimClassifier
from adrian.settings import Company

MAX_CHARS = 2000
MEANING = {
    ClaimType.DAMAGED: "the item arrived physically harmed: broken, cracked, dented, torn, leaking",
    ClaimType.WRONG: "a different item, size, colour, model or brand was delivered",
    ClaimType.DEFECTIVE: "the item looks fine, with no visible harm, but does not work properly",
    ClaimType.MISSING: "the parcel, one of the items, or a part never arrived",
    ClaimType.OVERCHARGED: "the customer paid more money than they should have",
}


class ClassifierError(RuntimeError):
    """No usable claim type. The claim goes to a person."""


class Judgement(BaseModel):
    """The only reply Ollama may produce, so text in a claim cannot make it say anything else."""

    label: ClaimType


def question(text: str) -> str:
    kinds = "\n".join(f"- {kind}: {meaning}" for kind, meaning in MEANING.items())
    return (
        f"Which one problem does this message to an online shop describe?\n{kinds}\n"
        "- other: none of these, such as a late order, a return, a question or thanks\n\n"
        f"Message: {text[:MAX_CHARS]}"
    )


class LlamaOpinion:
    """Names a claim type. It cannot say how sure it is."""

    def __init__(self, company: Company):
        self._attempts = company.llm.attempts
        self._llm = ChatOllama(
            model=company.llm.model,
            temperature=0,
            seed=0,
            num_ctx=4096,  # must match the planner: Ollama reloads the model when this changes
            num_predict=30,
            keep_alive="30m",
            client_kwargs={"timeout": company.llm.timeout_seconds},
        )

    def label(self, text: str) -> ClaimType:
        chat = self._llm.with_structured_output(Judgement, method="json_schema")
        error: Exception | None = None
        for _ in range(self._attempts):
            try:
                reply = chat.invoke(question(text))
                if reply is None:
                    raise ValueError("empty reply")
                return reply.label
            except httpx.TimeoutException as caught:
                error = caught
                break  # trying again would double the customer's wait
            except Exception as caught:
                error = caught
        raise ClassifierError(f"no second opinion: {type(error).__name__}") from error


class TwoOpinions:
    """DistilBERT's answer counts only if Llama, which does not see it, gives the same one."""

    def __init__(self, first: ClaimClassifier, second: LlamaOpinion, threshold: float):
        self._first, self._second, self._threshold = first, second, threshold

    def predict(self, text: str) -> tuple[ClaimType, float]:
        kind, sure = self._first.predict(text)
        if not sure >= self._threshold:
            return kind, sure  # already unsure, so Llama's time would be wasted
        # If Llama fails this raises, and the claim goes to a person.
        return (kind, sure) if self._second.label(text) == kind else (kind, 0.0)


class NoClassifier:
    """Stands in when the trained model is not on this computer. Every claim goes to a person."""

    def predict(self, text: str) -> tuple[ClaimType, float]:
        raise ClassifierError("the trained claim classifier is missing")
