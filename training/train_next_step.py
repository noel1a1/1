"""Trains the learned ranking on 100 SYNTHETIC messages.

Run: uv run --env-file .env python -m training.train_next_step
"""

import numpy as np
import yaml
from sklearn.linear_model import LogisticRegression

from adrian.knowledge.meaning import Embedder
from adrian.models.next_step import MODEL_FILE, STEPS, features
from adrian.settings import ROOT
from training.track import track

MESSAGES = ROOT / "data" / "synthetic" / "next_steps.yaml"


def main() -> None:
    rows = yaml.safe_load(MESSAGES.read_text(encoding="utf-8"))["train"]
    embedder = Embedder()
    x = np.stack([features(embedder.question(r["message"]), r["waiting_for"]) for r in rows])
    y = [STEPS.index(r["step"]) for r in rows]
    model = LogisticRegression(alpha=0.1, max_iter=2000).fit(x, y)
    MODEL_FILE.parent.mkdir(exist_ok=True)
    np.savez(MODEL_FILE, weights=model.coef_, bias=model.intercept_)
    known = float((model.predict(x) == y).mean())
    params = {"rows": len(rows), "alpha": 0.1, "data": "SYNTHETIC"}
    track("next-step", params, {"training_accuracy": known}, MODEL_FILE)
    print(f"trained on {len(rows)} SYNTHETIC messages, saved {MODEL_FILE.name}")


if __name__ == "__main__":
    main()
