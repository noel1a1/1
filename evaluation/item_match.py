"""Does the photo show the item that was ordered? REAL catalogue photos, split by product.

    uv run --env-file .env python -m evaluation.item_match validation   # choose
    uv run --env-file .env python -m evaluation.item_match test         # report once

Each product's second photo plays the customer's photo. It is claimed as the right item, as an
item of another type, and as a different item of the same type. Rule fixed before any score was
seen: accept the most right photos while accepting at most 1% of photos of another type.

Three methods: the app today (photo against words), CLIP photo against catalogue photo, and the
same after a small layer is trained on pairs of photos from the training products.
"""

import sys

import numpy as np
import open_clip
import torch
from scipy.stats import binomtest

from adrian.models.vision import NOT_THE_ITEM
from adrian.settings import load_company
from evaluation.photo_vectors import photo_vectors
from evaluation.product_photos import load

MOST_WRONG, OTHER_ITEMS = 0.01, 5  # the demo store sells six products


def adapt(first: np.ndarray, second: np.ndarray) -> torch.Tensor:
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
    return layer.detach()


def main() -> None:
    part = sys.argv[1]
    if part not in ("validation", "test"):
        sys.exit("say validation or test")
    vectors, sample = photo_vectors(), load()
    limits = load_company().thresholds
    pairs = [p for p in sample if p.main in vectors and p.other in vectors]

    def photos(split):
        rows = [p for p in pairs if p.split == split]
        return (
            rows,
            np.stack([vectors[p.main] for p in rows]),
            np.stack([vectors[p.other] for p in rows]),
        )

    layer = adapt(*photos("train")[1:]).numpy()
    rows, catalogue, sent = photos(part)
    kinds = sorted({p.kind for p in sample})
    kind = np.array([kinds.index(p.kind) for p in rows])
    rng = np.random.default_rng(0)
    # For each photo: the right product, one of another type, and another of the same type.
    everyone = np.arange(len(rows))
    other = np.array([rng.choice(everyone[kind != k]) for k in kind])
    twin = np.array(
        [rng.choice(everyone[(kind == k) & (everyone != i)]) for i, k in enumerate(kind)]
    )
    claims = {"right item": everyone, "another type": other, "same type": twin}

    model, _, _ = open_clip.create_model_and_transforms("ViT-B-32", pretrained="laion2b_s34b_b79k")
    model.eval()
    prompts = [f"a photo of a {k}" for k in kinds] + list(NOT_THE_ITEM)
    with torch.inference_mode():
        words = model.encode_text(open_clip.get_tokenizer("ViT-B-32")(prompts))
        words = (words / words.norm(dim=1, keepdim=True)).numpy()
        scale = float(model.logit_scale.exp())
    fit = scale * sent @ words.T

    def by_words(claimed):
        """As in the app: the claimed item against other items on sale and unrelated things."""
        result = []
        for i, asked in enumerate(kind[claimed]):
            rest = [k for k in {kind[i], *rng.choice(len(kinds), OTHER_ITEMS)} if k != asked]
            row = np.concatenate([[fit[i, asked]], fit[i, rest], fit[i, len(kinds) :]])
            result.append(1 / np.exp(row - row[0]).sum())
        return np.array(result)

    def by_photo(new, old):
        new, old = (v / np.linalg.norm(v, axis=1, keepdims=True) for v in (new, old))
        return lambda claimed: (new * old[claimed]).sum(1)

    methods = {
        "words (the app)": (by_words, CHOSEN.get("words (the app)")),
        "catalogue photo": (by_photo(sent, catalogue), CHOSEN.get("catalogue photo")),
        "catalogue photo, adapted": (
            by_photo(sent @ layer, catalogue @ layer),
            CHOSEN.get("catalogue photo, adapted"),
        ),
    }
    print(f"REAL catalogue photos, {part}: {len(rows)} products, {len(kinds)} types")
    for name, (method, limit) in methods.items():
        scores = {claim: method(claimed) for claim, claimed in claims.items()}
        if part == "validation":
            limit = float(np.nextafter(np.quantile(scores["another type"], 1 - MOST_WRONG), 2))
        elif limit is None:
            sys.exit("choose on validation first")
        print(f"{name}, accepted at {limit:.4f}")
        for claim, values in scores.items():
            hit = int((values >= limit).sum())
            low, high = binomtest(hit, len(values)).proportion_ci()
            print(f"  {claim:13} {hit:4} of {len(values)} = {hit / len(values):.1%}", end="")
            print(f" ({low:.1%} to {high:.1%})")
        if method is by_words:
            now = [f"{(v >= limits.item_match_score).mean():.1%}" for v in scores.values()]
            print(f"  at today's {limits.item_match_score}: {', '.join(now)}")


# From validation, before the test run.
CHOSEN = {
    "words (the app)": 0.9318,
    "catalogue photo": 0.5343,
    "catalogue photo, adapted": 0.2427,
}

if __name__ == "__main__":
    main()
