"""Trains the layer that compares a customer's photo with the shop's catalogue photo.

Run: uv run --env-file .env python -m training.train_item_match

REAL catalogue photos (Amazon Berkeley Objects). The layer learns from the training products only.
Validation products then set the 0 to 1 scale and the threshold: at most 1% of photos of another
type of product may be accepted. Copy the printed threshold into config/companies.
"""

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression

from adrian.models.item_match import MODEL_FILE, ItemMatcher
from evaluation.item_match import MOST_WRONG, claims_for, photos
from training.track import track


def adapt(first: np.ndarray, second: np.ndarray) -> np.ndarray:
    """Learns a layer that pulls two photos of one product together and pushes others apart."""
    torch.manual_seed(0)
    a, b = torch.tensor(first), torch.tensor(second)
    layer = torch.eye(a.shape[1], requires_grad=True)
    start = torch.eye(a.shape[1])
    optimiser = torch.optim.Adam([layer], lr=1e-3)
    for _ in range(20):  # a fixed length, so validation does not choose the stopping point
        for batch in torch.randperm(len(a)).split(256):
            x, y = (torch.nn.functional.normalize(v[batch] @ layer, dim=1) for v in (a, b))
            scores, same = 20 * x @ y.T, torch.arange(len(batch))
            loss = torch.nn.functional.cross_entropy(scores, same)
            loss = loss + torch.nn.functional.cross_entropy(scores.T, same)
            loss = loss + 0.01 * ((layer - start) ** 2).sum()
            optimiser.zero_grad()
            loss.backward()
            optimiser.step()
    return layer.detach().numpy()


def main() -> None:
    layer = adapt(*photos("train")[1:])
    MODEL_FILE.parent.mkdir(exist_ok=True)
    np.savez(MODEL_FILE, layer=layer, weight=1.0, bias=0.0)
    rows, catalogue, sent = photos("validation")
    claims = claims_for(rows)
    raw = ItemMatcher()
    right, wrong = (
        raw.similarity(sent, catalogue[claims[name]]) for name in ("right item", "another type")
    )
    scale = LogisticRegression(alpha=1e-6).fit(
        np.concatenate([right, wrong])[:, None], np.repeat([1, 0], len(rows))
    )
    np.savez(MODEL_FILE, layer=layer, weight=scale.coef_[0, 0], bias=scale.intercept_[0])
    scores = ItemMatcher().score(sent, catalogue[claims["another type"]])
    limit = np.nextafter(np.quantile(scores, 1 - MOST_WRONG), 2)
    good = ItemMatcher().score(sent, catalogue)
    print(f"validation, {len(rows)} products: threshold {limit:.4f}")
    print(f"right items accepted: {(good >= limit).mean():.1%}")
    print("scores of right items, 10th to 90th percentile:", end=" ")
    print(np.quantile(good, [0.1, 0.25, 0.5, 0.9]).round(3).tolist())
    track(
        "item-match",
        {"data": "REAL catalogue photos", "products": len(rows), "passes": 20},
        {"threshold": float(limit), "right_items_accepted": float((good >= limit).mean())},
        MODEL_FILE,
    )
    print(f"saved {MODEL_FILE.name}, {MODEL_FILE.stat().st_size // 1000} KB")


if __name__ == "__main__":
    main()
