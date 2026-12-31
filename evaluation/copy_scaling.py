"""How long finding the closest earlier photos takes as photos pile up. Random descriptions.

Run: uv run python -m evaluation.copy_scaling
"""

import tempfile
import time
from pathlib import Path

import numpy as np
import sqlalchemy as sa

from adrian.storage.store import Store
from adrian.storage.tables import photo_descriptions, photos

SIZE = 512
with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as folder:
    store = Store(f"sqlite:///{Path(folder) / 'x.db'}", "demokart")
    rng, have = np.random.default_rng(0), 0
    question = rng.normal(size=SIZE).astype(np.float32)
    for total in (1_000, 10_000, 50_000):
        vectors = rng.normal(size=(total - have, SIZE)).astype(np.float32)
        ids = range(have, total)
        with store.engine.begin() as db:
            db.execute(
                sa.insert(photos),
                [
                    {"tenant_id": "demokart", "photo_hash": str(n), "order_id": str(n), "jpeg": b""}
                    for n in ids
                ],
            )
            db.execute(
                sa.insert(photo_descriptions),
                [
                    {"tenant_id": "demokart", "photo_hash": str(n), "description": v.tobytes()}
                    for n, v in zip(ids, vectors, strict=True)
                ],
            )
        have = total
        took = []
        for _ in range(3):
            started = time.perf_counter()
            rows = store.photos_of_other_orders("none")
            table = np.stack([np.frombuffer(d, np.float32) for _, d in rows])
            (table @ question).argsort()[-5:]
            took.append(time.perf_counter() - started)
        print(f"{total:6} photos: {min(took) * 1000:.0f} ms, {table.nbytes / 1e6:.0f} MB read")
    store.engine.dispose()
