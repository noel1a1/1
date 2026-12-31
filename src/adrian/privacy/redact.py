"""Removes contact and payment details before text is stored, logged or sent to a model."""

import re

_RULES: tuple[tuple[str, str], ...] = (
    (r"\b[\w.+-]+@[\w-]+(\.[\w-]+)+\b", "[email]"),
    (r"\b[\w.-]{2,}@[a-zA-Z]{2,}\b", "[upi]"),
    (r"(?<![\w-])(?:\d[ -]?){13,19}(?!\d)", "[card]"),
    (r"(?<![\w-])\d{4}[ -]?\d{4}[ -]?\d{4}(?!\d)", "[id number]"),
    (r"(?<![\w-])(?:\+?91[ -]?|0)?[6-9](?:[ -]?\d){9}(?!\d)", "[phone]"),
    (r"\b[A-Z]{5}\d{4}[A-Z]\b", "[id number]"),
    (r"\b[A-Z]{4}0[A-Z0-9]{6}\b", "[bank code]"),
)
_COMPILED = tuple((re.compile(p), label) for p, label in _RULES)
_DEVANAGARI_DIGITS = str.maketrans("०१२३४५६७८९", "0123456789")


def redact(text: str) -> str:
    text = text.translate(_DEVANAGARI_DIGITS)
    for pattern, label in _COMPILED:
        text = pattern.sub(label, text)
    return text
