"""Asks the local Llama to write SYNTHETIC training claims. Needs Ollama running.

Run: uv run python training/generate_claims.py [claims per label and English]

The test claims came from a different author, so a model trained on these is not tested on its
own phrasing. Near-copies of the test claims are dropped as well.
"""

import itertools
import random
import sys
import time
from pathlib import Path

from langchain_ollama import ChatOllama
from pydantic import BaseModel, Field, ValidationError

from adrian.datasets.claims import ClaimRecord, English, Origin, Split, save
from adrian.datasets.splits import drop_near_copies, has_copy_in
from adrian.datasets.synthetic import load_eval
from adrian.domain.models import ClaimType

PER_CALL = 5
OUT = Path(__file__).parents[1] / "data" / "synthetic" / "claims_train.jsonl"
MEANING = {
    ClaimType.DAMAGED: "the item arrived physically harmed: broken, cracked, dented, torn, leaking",
    ClaimType.WRONG: "a different item, size, colour, model or brand was delivered",
    ClaimType.DEFECTIVE: "the item looks fine, with no visible harm, but does not work properly",
    ClaimType.MISSING: "the parcel, one of the items, or a part never arrived",
    ClaimType.OVERCHARGED: "the customer paid more money than they should have",
    ClaimType.OTHER: "NOT a problem with the item or the bill. Instead they {other}",
}
OTHER = [
    "ask where a late order is",
    "ask how to return something they simply do not want",
    "want to cancel an order",
    "want to change the delivery address or time",
    "ask a question about a product before buying",
    "cannot log in to their account",
    "ask when an approved refund will arrive",
    "say thank you or give general feedback",
    "send a vague message that does not say what the problem is",
]
STYLE = {
    English.INDIAN: "an Indian customer writing everyday Indian English (English words only)",
    English.OTHER: "a customer from the US or UK writing everyday English",
}
PRODUCTS = (  # noqa: SIM905 - easier to read as text
    "phone, headphones, kettle, shoes, dress, book, lamp, chair, toy, backpack, blender, watch, "
    "bedsheet, perfume, bicycle, printer, pan, shampoo, jacket, table, glasses, charger, rug, "
    "tool kit, sunglasses, board game, snacks, pillow, camera, heater"
).split(", ")
TONES = ["polite", "angry", "worried", "short and blunt", "chatty", "formal", "confused", "tired"]
LENGTHS = ["under 10 words", "10 to 20 words", "two sentences", "20 to 40 words"]


class Messages(BaseModel):
    messages: list[str] = Field(min_length=PER_CALL, max_length=PER_CALL)


class Judgement(BaseModel):
    label: ClaimType


def llama(seed: int, temperature: float, limit: int, shape: type[BaseModel]):
    model = ChatOllama(
        model="llama3.2:3b",
        temperature=temperature,
        seed=seed,
        num_predict=limit,
        keep_alive="30m",
        client_kwargs={"timeout": 120},
    )
    return model.with_structured_output(shape, method="json_schema")


def judge(text: str) -> ClaimType | None:
    """Labels a message again without being told what it was meant to be."""
    kinds = "\n".join(f"- {k}: {v}" for k, v in MEANING.items() if k is not ClaimType.OTHER)
    question = (
        f"Which one problem does this message to an online shop describe?\n{kinds}\n"
        "- other: none of these, such as a late order, a return, a question or thanks\n\n"
        f"Message: {text}"
    )
    try:
        return llama(0, 0.0, 30, Judgement).invoke(question).label
    except Exception:
        return None  # counts as a disagreement


def prompt(label: ClaimType, english: English, rng: random.Random) -> str:
    meaning = MEANING[label].format(other=rng.choice(OTHER))
    products = ", ".join(rng.sample(PRODUCTS, PER_CALL))
    return (
        f"Write {PER_CALL} different messages to an online shop, each from {STYLE[english]}.\n"
        f"In every message the problem is: {meaning}.\n"
        f"Use one of these products in each: {products}.\n"
        f"Tone: {rng.choice(TONES)}. Length: {rng.choice(LENGTHS)}.\n"
        "Start each message differently. Write what a real person would type, with no names, "
        "order numbers, phone numbers or placeholders."
    )


def main() -> None:
    wanted = int(sys.argv[1]) if len(sys.argv) > 1 else 120
    rng, start, records, failed = random.Random(7), time.time(), [], 0  # noqa: S311
    for label, english in itertools.product(ClaimType, English):
        found = 0
        for call in range(wanted // PER_CALL):
            model = llama(rng.randrange(1 << 30), 1.0, 600, Messages)
            try:
                texts = model.invoke(prompt(label, english, rng)).messages
            except Exception as error:
                failed += 1
                print(f"skipped a call: {type(error).__name__}")
                continue
            for i, text in enumerate(texts):
                try:
                    record = ClaimRecord(
                        claim_id=f"llama-{label}-{english}-{call:03}-{i}",
                        writer="MODEL",
                        text=text.strip().strip('"'),
                        english=english,
                        origin=Origin.SYNTHETIC,
                        label=label,
                        split=Split.TRAIN,
                    )
                except ValidationError:  # empty, far too long, or holds contact details
                    failed += 1
                    continue
                if "[" not in record.text and "{" not in record.text:
                    records.append(record)
                    found += 1
        print(f"{label}/{english}: {found}, {time.time() - start:.0f}s", flush=True)
    kept, copies = drop_near_copies(records)
    leaks = has_copy_in([r.text for r in kept], [r.text for r in load_eval()])
    kept = [r for r, leak in zip(kept, leaks, strict=True) if not leak]
    kept = [r.model_copy(update={"second_label": judge(r.text)}) for r in kept]
    save(kept, OUT)
    agreed = sum(r.label == r.second_label for r in kept)
    print(f"labelled the same on a blind second look: {agreed} of {len(kept)}")
    print(f"written {len(records)}, near-copies {len(copies)}, like a test claim {leaks.sum()},")
    print(f"rejected {failed}, kept {len(kept)}")


if __name__ == "__main__":
    main()
