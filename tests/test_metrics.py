import pytest

from adrian.metrics import error_rate, word_errors


@pytest.mark.parametrize(
    "reference, heard, expected",
    [
        ("The mug is broken.", "the mug is broken", (0, 4)),
        ("don't send it", "dont send it", (0, 3)),
        ("the mug is broken", "the mug broken", (1, 4)),
        ("the mug is broken", "the big mug is spoken", (2, 4)),
        ("the mug", "", (2, 2)),
        ("", "noise", (1, 0)),
    ],
)
def test_word_errors(reference, heard, expected):
    assert word_errors(reference, heard) == expected


def test_error_rate_weighs_long_clips_more():
    rate, low, high = error_rate([(0, 90), (10, 10)])
    assert rate == pytest.approx(0.1)
    assert 0 <= low <= rate <= high <= 1
