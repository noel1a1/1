"""Runs one real recording and photo through the full path with every real model.

    python evaluation/full_path_live.py RECORDING PHOTO

Uses a throwaway database, so it can be repeated.
"""

import sys
import tempfile
import time
from pathlib import Path

from adrian.bootstrap import build
from adrian.domain.models import ClaimInput

CLAIMS = [
    ("voice and photo", "C-01", "DK-1002", "", True, True),
    ("typed damage claim, photo shows none", "C-01", "DK-1002", "", False, True),
    ("vague message", "C-01", "DK-1001", "the thing is bad, fix this", False, False),
    ("unsafe", "C-02", "DK-1005", "Lamp broke and gave me a shock, refund", False, False),
    ("late", "C-01", "DK-1003", "Bottle arrived broken, refund please", False, False),
]


def main() -> None:
    audio, photo = (Path(p).read_bytes() for p in sys.argv[1:3])
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as folder:
        for i, (name, customer, order, text, use_audio, use_photo) in enumerate(CLAIMS):
            if i == 0:
                start = time.perf_counter()
                app = build(f"sqlite:///{Path(folder, 'a.db').as_posix()}")
                print(f"start-up {time.perf_counter() - start:.0f}s")
            if name.startswith("typed"):
                text = "My earbuds case arrived broken, I want a refund"
                app = build(f"sqlite:///{Path(folder, 'b.db').as_posix()}")
            start = time.perf_counter()
            r = app.handle(
                ClaimInput(
                    customer_id=customer,
                    order_id=order,
                    text=text,
                    audio=audio if use_audio else None,
                    photo=photo if use_photo else None,
                )
            )
            e, q = r.evidence, r.ruling.question
            print(f"\n{name}: {time.perf_counter() - start:.1f}s")
            print(f"  type {e.claim_type.value} ({e.claim_confidence:.2f}), photo {e.photo}")
            print(f"  planned by {r.plan.source}: {r.plan.action.value} ({r.plan.reason})")
            print(f"  result: {r.action.value} {q.value if q else ''} {r.ruling.reasons}")
        app.p.store.engine.dispose()


if __name__ == "__main__":
    main()
