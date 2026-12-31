"""One collected claim, and the checks it must pass before it counts.

Collected claims live in data/private/, which Git ignores.
"""

import json
from enum import StrEnum
from pathlib import Path
from typing import Self

from pydantic import Field, model_validator

from adrian.domain.models import ClaimType, Frozen
from adrian.privacy.redact import redact


class English(StrEnum):
    """Results are reported for each group. The writer says which one fits them."""

    INDIAN = "indian"
    OTHER = "other"


class Origin(StrEnum):
    ROLE_PLAYED = "role_played"  # written by a volunteer from a scenario card
    REAL = "real"  # the writer's own past problem
    SYNTHETIC = "synthetic"  # written by a model or a template


class Split(StrEnum):
    TRAIN = "train"
    VALIDATION = "validation"
    TEST = "test"  # human claims only
    SYNTHETIC_VALIDATION = "synthetic_validation"
    SYNTHETIC_TEST = "synthetic_test"


_HUMAN_ONLY = {Split.VALIDATION, Split.TEST}
_SYNTHETIC_ONLY = {Split.SYNTHETIC_VALIDATION, Split.SYNTHETIC_TEST}


class ClaimRecord(Frozen):
    claim_id: str = Field(pattern=r"^[\w-]+$")
    writer: str = Field(pattern=r"^(V\d{2,}|OWNER|MODEL)$")  # a code, never a name
    text: str = Field(min_length=1, max_length=2000)
    english: English
    origin: Origin
    card: str | None = None
    label: ClaimType | None = None  # the owner's label
    second_label: ClaimType | None = None  # given without seeing the first
    split: Split | None = None

    @model_validator(mode="after")
    def check(self) -> Self:
        synthetic = self.origin is Origin.SYNTHETIC
        if self.split in (_HUMAN_ONLY if synthetic else _SYNTHETIC_ONLY):
            raise ValueError("synthetic and human claims are never tested together")
        if (self.writer == "MODEL") != synthetic:
            raise ValueError("synthetic claims, and only those, have the writer MODEL")
        if redact(self.text) != self.text:
            raise ValueError("remove contact or payment details first")
        return self


def save(records: list[ClaimRecord], path: Path) -> None:
    lines = [record.model_dump_json() for record in records]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def load(path: Path) -> list[ClaimRecord]:
    lines = path.read_text(encoding="utf-8").splitlines()
    records = [ClaimRecord.model_validate(json.loads(line)) for line in lines if line.strip()]
    ids = [record.claim_id for record in records]
    if len(ids) != len(set(ids)):
        raise ValueError("two claims share an id")
    return records
