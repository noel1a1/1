"""Fine-tunes DistilBERT on SYNTHETIC claims, one seed per run. Never reads the test claims.

Run: uv run --env-file .env python -m training.train_claim_type SEED [CPU threads]
"""

import sys

from adrian.datasets.claims import Split, load
from adrian.datasets.splits import is_hinglish
from adrian.datasets.synthetic import EVAL_FILE, load_eval
from adrian.models.claim_type import load_templates
from adrian.models.fine_tuned import LABELS
from training.fine_tune import Rows, fine_tune


def training_claims() -> Rows:
    """English only: Llama's claims where both labels agree, plus the Phase 0 English patterns."""
    written = load(EVAL_FILE.with_name("claims_train.jsonl"))
    agreed = [(r.text, str(r.label)) for r in written if r.label == r.second_label]
    agreed = [(text, label) for text, label in agreed if not is_hinglish(text)]
    return agreed + list(zip(*load_templates(languages=("en",)), strict=True))


if __name__ == "__main__":
    fine_tune(
        training_claims(),
        [(r.text, str(r.label)) for r in load_eval() if r.split is Split.SYNTHETIC_VALIDATION],
        LABELS,
        "claim-type",
        seed=int(sys.argv[1]),
        threads=int(sys.argv[2]) if len(sys.argv) > 2 else 6,
        passes=4,
        batch=16,
        data="SYNTHETIC",
    )
