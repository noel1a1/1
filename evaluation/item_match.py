"""Does the photo show the item that was ordered? REAL catalogue photos, split by product.

    uv run --env-file .env python -m evaluation.item_match validation
    uv run --env-file .env python -m evaluation.item_match test         # report once

Each product's second photo plays the customer's photo. It is claimed as the right item, as an
item of another type, and as a different item of the same type. Rule fixed before any score was
seen: accept the most right photos while accepting at most 1% of photos of another type.

Three methods: photo against words (used until January 2027), CLIP photo against catalogue photo,
and the same through the layer from training/train_item_match.py, which is what the app uses.
All thresholds come from validation.
"""

import sys

import numpy as np
import open_clip
import torch
from scipy.stats import binomtest

from adrian.models.item_match import ItemMatcher
from adrian.settings import load_company
from evaluation.photo_vectors import photo_vectors
from evaluation.product_photos import Product, load

MOST_WRONG, OTHER_ITEMS = 0.01, 5  # the demo store sells six products
NOT_THE_ITEM = (
    "a photo of a person",
    "a photo of a pet",
    "a photo of food",
    "a photo of a street",
    "a photo of an empty room",
    "a screenshot of text",
    "a photo of a cardboard box",
    "a photo of clothes",
    "a photo of a car",
)


def photos(split: str) -> tuple[list[Product], np.ndarray, np.ndarray]:
    """Products with two photos, and the CLIP vectors of the first and the second."""
    vectors = photo_vectors()
    rows = [p for p in load() if p.split == split and p.main in vectors and p.other in vectors]
    return (
        rows,
        np.stack([vectors[p.main] for p in rows]),
        np.stack([vectors[p.other] for p in rows]),
    )


def claims_for(rows: list[Product]) -> dict[str, np.ndarray]:
    """For each photo: the right product, one of another type, and another of the same type."""
    kind = np.array([p.kind for p in rows])
    rng, everyone = np.random.default_rng(0), np.arange(len(rows))
    other = np.array([rng.choice(everyone[kind != k]) for k in kind])
    twin = [rng.choice(everyone[(kind == k) & (everyone != i)]) for i, k in enumerate(kind)]
    return {"right item": everyone, "another type": other, "same type": np.array(twin)}


def main() -> None:
    part = sys.argv[1]
    if part not in ("validation", "test"):
        sys.exit("say validation or test")
    matcher = ItemMatcher()
    rows, catalogue, sent = photos(part)
    kinds = sorted({p.kind for p in load()})
    kind = np.array([kinds.index(p.kind) for p in rows])
    claims = claims_for(rows)
    rng = np.random.default_rng(1)

    model, _, _ = open_clip.create_model_and_transforms("ViT-B-32", pretrained="laion2b_s34b_b79k")
    model.eval()
    prompts = [f"a photo of a {k}" for k in kinds] + list(NOT_THE_ITEM)
    with torch.inference_mode():
        words = model.encode_text(open_clip.get_tokenizer("ViT-B-32")(prompts))
        words = (words / words.norm(dim=1, keepdim=True)).numpy()
        scale = float(model.logit_scale.exp())
    fit = scale * sent @ words.T

    def by_words(claimed):
        """The claimed item against other items on sale and unrelated things."""
        result = []
        for i, asked in enumerate(kind[claimed]):
            rest = [k for k in {kind[i], *rng.choice(len(kinds), OTHER_ITEMS)} if k != asked]
            row = np.concatenate([[fit[i, asked]], fit[i, rest], fit[i, len(kinds) :]])
            result.append(1 / np.exp(row - row[0]).sum())
        return np.array(result)

    methods = {
        "words": (by_words, 0.9318),
        "catalogue photo": (lambda claimed: (sent * catalogue[claimed]).sum(1), 0.5343),
        "catalogue photo, trained (the app)": (
            lambda claimed: matcher.score(sent, catalogue[claimed]),
            load_company().thresholds.item_match_score,
        ),
    }
    print(f"REAL catalogue photos, {part}: {len(rows)} products, {len(kinds)} types")
    for name, (method, limit) in methods.items():
        scores = {claim: method(claimed) for claim, claimed in claims.items()}
        print(f"{name}, accepted at {limit:.4f}")
        for claim, values in scores.items():
            hit = int((values >= limit).sum())
            low, high = binomtest(hit, len(values)).proportion_ci()
            print(f"  {claim:13} {hit:4} of {len(values)} = {hit / len(values):.1%}", end="")
            print(f" ({low:.1%} to {high:.1%})")


if __name__ == "__main__":
    main()
