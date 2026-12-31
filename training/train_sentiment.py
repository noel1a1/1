"""Fine-tunes DistilBERT on DynaSent: REAL sentences (mostly reviews) labelled by people.

Run: uv run --env-file .env python -m training.train_sentiment [SEED] [CPU threads]

It learns from a balanced sample, because the full set would take hours on a CPU.
"""

import random
import sys

from adrian.datasets.public import dynasent
from adrian.datasets.sources import datasets_dir
from adrian.datasets.splits import _plain
from adrian.models.fine_tuned import SENTIMENTS
from training.fine_tune import Rows, fine_tune

PER_LABEL = 8000


def sentiment_data() -> dict[str, Rows]:
    """The publisher's splits, without dev or test sentences that also appear in training."""
    data = dynasent(datasets_dir())
    known = {_plain(text) for text, _ in data["train"]}
    clean = {
        name: [(text, label) for text, label in data[name] if _plain(text) not in known]
        for name in ("dev", "test")
    }
    return {"train": data["train"], **clean}


def sample(rows: Rows, per_label: int = PER_LABEL) -> Rows:
    rng = random.Random(0)  # noqa: S311
    return [
        row
        for label in SENTIMENTS
        for row in rng.sample([r for r in rows if r[1] == label], per_label)
    ]


if __name__ == "__main__":
    data = sentiment_data()
    fine_tune(
        sample(data["train"]),
        data["dev"],
        SENTIMENTS,
        "sentiment",
        seed=int(sys.argv[1]) if len(sys.argv) > 1 else 0,
        threads=int(sys.argv[2]) if len(sys.argv) > 2 else 6,
        passes=1,
        batch=32,
        data="REAL: DynaSent v1.1, CC-BY-4.0",
    )
