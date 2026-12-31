"""Small, shared measures. Every reported number needs a sample size and an interval."""

import re

import numpy as np


def words(text: str) -> list[str]:
    """Lower case, no punctuation, apostrophes dropped: 'Don't' and 'dont' count as equal."""
    return re.sub(r"[^\w\s]", " ", re.sub(r"[’']", "", text.casefold())).split()


def word_errors(reference: str, heard: str) -> tuple[int, int]:
    """(changes needed to turn `heard` into `reference`, words in the reference)."""
    right, said = words(reference), words(heard)
    row = list(range(len(said) + 1))
    for i, word in enumerate(right, 1):
        previous, row[0] = row[0], i
        for j, other in enumerate(said, 1):
            change = previous + (word != other)
            previous, row[j] = row[j], min(change, row[j] + 1, row[j - 1] + 1)
    return row[-1], len(right)


def interval(measure, size: int, rounds: int = 2000) -> tuple[float, float]:
    """95% bootstrap interval. `measure` gets the positions of one random redraw."""
    rng = np.random.default_rng(0)
    draws = [measure(rng.integers(0, size, size)) for _ in range(rounds)]
    low, high = np.nanpercentile(draws, [2.5, 97.5])
    return float(low), float(high)


def error_rate(pairs: list[tuple[int, int]]) -> tuple[float, float, float]:
    """Word error rate with its interval, redrawing whole clips."""
    counts = np.array(pairs)

    def rate(rows):
        return counts[rows, 0].sum() / counts[rows, 1].sum()

    return rate(np.arange(len(counts))), *interval(rate, len(counts))
