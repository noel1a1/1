"""How long claims take with the real models on this computer, step by step.

Run: uv run --env-file .env python -m evaluation.real_speed      (needs Ollama)

SYNTHETIC validation claims, one worker, one claim at a time, in a throwaway database. Half carry
a catalogue photo. The first claim is left out, because Ollama and the caches are still cold.
"""

import json
import os
import tempfile
import time
from pathlib import Path

import numpy as np

CLAIMS = 40


def main():
    from adrian.bootstrap import build_all
    from adrian.datasets.claims import Split
    from adrian.datasets.synthetic import load_eval
    from adrian.service.intake import receive
    from adrian.service.office import Office
    from adrian.service.worker import Worker
    from adrian.settings import ROOT, load_company
    from adrian.storage.tables import connect
    from evaluation.many_orders import PER_CUSTOMER, ManyOrders

    rows = [r for r in load_eval() if r.split is Split.SYNTHETIC_VALIDATION]
    texts = [r.text for r in np.random.default_rng(0).permutation(np.array(rows, dtype=object))]
    engine = connect(os.environ["ADRIAN_DATABASE_URL"])
    office = Office.open(load_company(), engine, ManyOrders("demokart", CLAIMS))
    started = time.perf_counter()
    worker = Worker(office.jobs, build_all({"demokart": office}))
    print(f"Loading the models took {time.perf_counter() - started:.0f} s")
    photos = sorted((ROOT / "data" / "demo" / "catalogue").glob("*.jpg"))
    for n, text in enumerate(texts[:CLAIMS]):
        files = {"photo": photos[n % len(photos)].read_bytes()} if n % 2 else {}
        receive(office, f"P-{n // PER_CUSTOMER}", f"L-{n}", text, files, None)
        worker.run_once()
    runs = sorted(office.store.runs_since(0), key=lambda r: r["at"])[1:]
    seconds = np.array([r["seconds"] for r in runs])
    print(
        f"SYNTHETIC, n={len(runs)}: median {np.median(seconds):.2f} s, 95% within "
        f"{np.quantile(seconds, 0.95):.2f} s, mean {seconds.mean():.2f} s, so about "
        f"{3600 / seconds.mean():.0f} an hour with one worker"
    )
    for step in json.loads(runs[0]["steps"]):
        took = np.array([json.loads(r["steps"])[step] for r in runs])
        print(
            f"  {step:11} median {np.median(took):.3f} s, 95% within {np.quantile(took, 0.95):.3f}"
        )
    print("failures:", sum(r["failures"] != "[]" for r in runs))
    engine.dispose()


if __name__ == "__main__":
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as folder:
        os.environ["ADRIAN_DATA_DIR"] = folder
        os.environ["ADRIAN_DATABASE_URL"] = f"sqlite:///{Path(folder) / 'speed.db'}"
        main()
