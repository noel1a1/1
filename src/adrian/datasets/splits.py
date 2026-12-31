"""Splits claims so that the test set stays honest.

All claims by one writer stay in one split, and near-copies never sit in two splits.
"""

import hashlib
import re
from collections import defaultdict

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import cohen_kappa_score

from adrian.datasets.claims import ClaimRecord, Origin, Split

NEAR_COPY = 0.85  # provisional: character 3-5 gram cosine similarity. Check on collected claims


def _plain(text: str) -> str:
    # Keeps every script: \w would drop the vowel signs that Hindi words need.
    text = re.sub(r"[!-/:-@\[-`{-~।…“”‘’]+", " ", text.casefold())
    return " ".join(text.split())


def near_copies(texts: list[str], limit: float = NEAR_COPY) -> list[tuple[int, int]]:
    if len(texts) < 2:
        return []
    vectors = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), preprocessor=_plain)
    try:
        rows = vectors.fit_transform(texts)
    except ValueError:  # nothing but punctuation
        return []
    pairs = (rows @ rows.T).tocoo()
    return sorted(
        (int(a), int(b))
        for a, b, score in zip(pairs.row, pairs.col, pairs.data, strict=True)
        if a < b and score >= limit
    )


def has_copy_in(texts: list[str], reference: list[str], limit: float = NEAR_COPY) -> np.ndarray:
    """For each text, whether `reference` holds a near-copy. Works in slices to limit memory."""
    vectors = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), preprocessor=_plain)
    base = vectors.fit_transform(reference).T.tocsc()
    rows = vectors.transform(texts)
    best = [
        (rows[i : i + 250] @ base).max(axis=1).toarray().ravel() for i in range(0, len(texts), 250)
    ]
    return np.concatenate(best) >= limit


def drop_near_copies(records: list[ClaimRecord]) -> tuple[list[ClaimRecord], list[str]]:
    """Keeps human text over synthetic, then the earlier claim. Returns what was dropped."""
    ordered = sorted(records, key=lambda r: r.origin is Origin.SYNTHETIC)
    copies = defaultdict(set)
    for a, b in near_copies([r.text for r in ordered]):
        copies[b].add(a)
    kept: list[int] = []
    for index in range(len(ordered)):
        if not copies[index] & set(kept):
            kept.append(index)
    kept_set = set(kept)
    dropped = [r.claim_id for i, r in enumerate(ordered) if i not in kept_set]
    return [ordered[i] for i in kept], dropped


def assign_splits(records: list[ClaimRecord], test_claims: int = 300) -> list[ClaimRecord]:
    """Whole writers go to test until it is full, then to validation. Synthetic text trains.

    The order of writers comes from a hash, so nobody picks who lands in the test set.
    """
    groups = defaultdict(list)
    for record in records:
        if record.origin is not Origin.SYNTHETIC:
            groups[record.writer].append(record)
    order = sorted(groups, key=lambda w: hashlib.sha256(f"adrian-1:{w}".encode()).hexdigest())
    chosen, filled = {}, 0
    for writer in order:
        chosen[writer] = Split.TEST if filled < test_claims else Split.VALIDATION
        filled += len(groups[writer])
    return [
        ClaimRecord.model_validate(
            record.model_dump() | {"split": chosen.get(record.writer, Split.TRAIN)}
        )
        for record in records
    ]


def check_splits(records: list[ClaimRecord]) -> None:
    """Raises if anything could leak from one split into another."""
    writers, texts = defaultdict(set), [r.text for r in records]
    for record in records:
        if record.split is None:
            raise ValueError(f"{record.claim_id} has no split")
        if record.origin is not Origin.SYNTHETIC:  # one model writes all synthetic claims
            writers[record.writer].add(record.split)
    shared = [writer for writer, splits in writers.items() if len(splits) > 1]
    if shared:
        raise ValueError(f"writers in more than one split: {shared}")
    for a, b in near_copies(texts):
        if records[a].split != records[b].split:
            raise ValueError(f"near-copies: {records[a].claim_id} and {records[b].claim_id}")


def agreement(records: list[ClaimRecord]) -> tuple[int, float]:
    """Number of claims labelled twice, and Cohen's kappa on them."""
    pairs = [(r.label, r.second_label) for r in records if r.label and r.second_label]
    if not pairs:
        raise ValueError("no claim has two labels yet")
    first, second = zip(*pairs, strict=True)
    if len({*first, *second}) == 1:
        return len(pairs), 1.0  # kappa is undefined when only one label was ever used
    return len(pairs), float(cohen_kappa_score(first, second))


# Everyday Hindi grammar words that are not English words. "yaar" and "bhai" are left out: people
# writing Indian English use them too.
_HINDI = frozenset(
    """
    hai hain hoon tha thi mein maine mene mera meri mere mujhe hum aap aapne aapka ka ki ke
    ko se nahi nahin nhi kya kyun kaise kab aur lekin par yeh ye woh wo kar karo karna kiya
    karun ho hua hui gaya gayi raha rahi aaya aaye aayaa aayi aayee bhi liya liye diya bahut
    galat toota paisa paise wapas kuch usmein iska jo
    """.split()  # noqa: SIM905
)


def is_hinglish(text: str) -> bool:
    """True when at least two different Hindi grammar words appear. One could be a typo."""
    words = set(re.findall(r"[a-z]+", text.lower()))
    return len(words & _HINDI) >= 2 or any("\u0900" <= letter <= "\u097f" for letter in text)
