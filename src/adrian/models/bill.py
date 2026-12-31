"""Reads the total from a photo of a bill, on this computer.

RapidOCR finds and reads pieces of text. Plain rules then look for the row that states the total.
What a bill says is a customer's claim, not proof: it can hold a payout back but never cause one.
"""

import re
from collections.abc import Sequence
from typing import NamedTuple

import numpy as np
from PIL import Image

MIN_READ_SCORE = 0.6

# The middle part allows Indian grouping, as in 1,25,000.
_NUMBER = re.compile(r"\d+(?:,\d{2}(?=,))*(?:[.,\s]\d{3})*(?:[.,]\d{1,2})?(?!\d)")
_NOT_TOTAL = re.compile(
    r"sub\W*t|qty|quantity|item|disc|sav|tax|gst|vat|change|kembali|point|round", re.I
)
_BEST = re.compile(
    r"grand\s*t|t[o0]tal\s*(amount|payable|due|bill|rp|rs|inr)|(amount|net)\s*(payable|due|total)|net\s*am(oun)?t",
    re.I,
)
_TOTAL = re.compile(r"\bt?[o0]ta[l1i]?\b|^t[o0]ta[l1i]|\bdue\b", re.I)


class Piece(NamedTuple):
    text: str
    left: float
    middle: float  # height on the page
    size: float


def to_paise(text: str) -> int | None:
    """'1,299.00', '1.299' and 'Rs 1 299' all mean 1299. Two last digits are the small coins."""
    found = _NUMBER.findall(re.sub(r"(?<=[.,])\s+(?=\d)", "", text))
    if not found:
        return None
    number = found[-1].strip()
    coins = re.search(r"[.,](\d{2})$", number)
    whole = re.sub(r"\D", "", number[: coins.start()] if coins else number)
    if not whole or len(whole) > 9:
        return None
    return int(whole) * 100 + (int(coins[1]) if coins else 0)


def rows(pieces: Sequence[Piece]) -> list[list[Piece]]:
    """Groups pieces that sit side by side, top to bottom, each from left to right."""
    found: list[list[Piece]] = []
    for piece in sorted(pieces, key=lambda p: p.middle):
        last = found[-1] if found else None
        if last and abs(piece.middle - np.mean([p.middle for p in last])) < 0.6 * piece.size:
            last.append(piece)
        else:
            found.append([piece])
    return [sorted(row, key=lambda p: p.left) for row in found]


def find_total(pieces: Sequence[Piece]) -> int | None:
    """The amount on the clearest 'total' row, or None when unsure."""
    best: tuple[int, int, int] | None = None
    largest = 0  # the largest price above the current row
    for place, row in enumerate(rows(pieces)):
        words = re.sub(r"\([^)]*\)", " ", " ".join(p.text for p in row))
        ending = re.sub(r"\([^)]*\)", " ", row[-1].text)
        amount = to_paise(ending)
        if amount is None:
            continue
        rank = 2 if _BEST.search(words) else 1 if _TOTAL.search(words) else 0
        if _NOT_TOTAL.search(words):
            rank = 0
        if rank and (best is None or (rank, place) > best[:2]):
            # A total below one of its own items was misread. No answer beats a wrong one.
            best = rank, place, amount if amount >= largest else 0
        if (
            len(row) > 1 and not _NOT_TOTAL.search(words) and re.search(r"\d[.,]\d", ending)
        ):  # looks like a price, not a code
            largest = max(largest, amount)
    return best[2] or None if best else None


class RapidBillReader:
    def __init__(self):
        from rapidocr import RapidOCR  # slow to import, and only needed for bills

        self._ocr = RapidOCR(params={"Global.log_level": "critical"})

    def pieces(self, bill: Image.Image) -> list[Piece]:
        result = self._ocr(np.asarray(bill.convert("RGB"))[:, :, ::-1])
        if result.txts is None:
            return []
        return [
            Piece(text, box[:, 0].min(), box[:, 1].mean(), np.ptp(box[:, 1]))
            for box, text, score in zip(result.boxes, result.txts, result.scores, strict=True)
            if score >= MIN_READ_SCORE
        ]

    def total_paise(self, bill: Image.Image) -> int | None:
        return find_total(self.pieces(bill))
