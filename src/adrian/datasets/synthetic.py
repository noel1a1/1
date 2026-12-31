"""Reads the synthetic claims kept for choosing thresholds and testing. Never train on them."""

import hashlib
import re
from collections import defaultdict
from pathlib import Path

from adrian.datasets.claims import ClaimRecord, English, Origin, Split
from adrian.domain.models import ClaimType
from adrian.settings import ROOT

EVAL_FILE = ROOT / "data" / "synthetic" / "claims_eval.txt"
_HEADER = re.compile(r"\[(\w+)/(\w+)\]")
VALIDATION_PER_GROUP = 8


def load_eval(path: Path = EVAL_FILE) -> list[ClaimRecord]:
    """In each group of label and English, a hash of the text picks the validation claims."""
    groups, current = defaultdict(list), None
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if header := _HEADER.fullmatch(line):
            current = ClaimType(header[1]), English(header[2])
        elif line and not line.startswith("#"):
            groups[current].append(line)
    records = []
    for (label, english), texts in groups.items():
        order = sorted(texts, key=lambda text: hashlib.sha256(text.encode()).hexdigest())
        for place, text in enumerate(order):
            chosen = place < VALIDATION_PER_GROUP
            records.append(
                ClaimRecord(
                    claim_id=f"syn-{label}-{english}-{place:02}",
                    writer="MODEL",
                    text=text,
                    english=english,
                    origin=Origin.SYNTHETIC,
                    label=label,
                    split=Split.SYNTHETIC_VALIDATION if chosen else Split.SYNTHETIC_TEST,
                )
            )
    return records
