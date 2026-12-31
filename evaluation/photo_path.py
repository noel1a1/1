"""How often would a photo of UNDAMAGED goods pass the photo checks? Each pass is a false approval.

    uv run --env-file .env python -m evaluation.photo_path validation   # choose
    uv run --env-file .env python -m evaluation.photo_path test         # report once

REAL catalogue photos, taken to show undamaged goods. Rule fixed before any score was seen: at
most 1% may score as damaged, and the limit may rise from 0.80 but not fall. How much REAL damage
is missed cannot be measured here: there are no damage photos.
"""

import sys

import numpy as np
from scipy.stats import binomtest

from adrian.models.item_match import ItemMatcher
from adrian.models.vision import ClipPhotoModel
from adrian.settings import load_company
from evaluation.item_match import claims_for, photos


def main() -> None:
    part = sys.argv[1]
    if part not in ("validation", "test"):
        sys.exit("say validation or test")
    limits = load_company().thresholds
    model, matcher = ClipPhotoModel(limits, {}), ItemMatcher()
    rows, catalogue, sent = photos(part)
    print(f"REAL photos of undamaged goods, {part}: {len(rows)}")
    # Whichever item is claimed, the prompts use that item's name, as in the app.
    results = {}
    for claim, claimed in claims_for(rows).items():
        names = [rows[i].kind for i in claimed]
        damage = np.array([model.damage(v, n) for v, n in zip(sent, names, strict=True)])
        results[claim] = damage, matcher.score(sent, catalogue[claimed]) >= limits.item_match_score
    if part == "validation":
        damage = results["right item"][0]
        for at in (0.5, 0.7, 0.8, 0.9, 0.95, 0.97, 0.98, 0.99, 0.995, 0.999):
            print(f"  damage >= {at}: {(damage >= at).mean():.1%}")
        print(f"  1% pass at {np.nextafter(np.quantile(damage, 0.99), 2):.4f}")
    for claim, (damage, matches) in results.items():
        for name, passed in (
            ("damage seen", damage >= limits.damage_score),
            ("damage seen and item accepted", (damage >= limits.damage_score) & matches),
        ):
            low, high = binomtest(int(passed.sum()), len(passed)).proportion_ci()
            print(f"  {claim:13} {name:30} {passed.sum():4} = {passed.mean():.1%}", end="")
            print(f" ({low:.1%} to {high:.1%})")
    seen = np.argsort(-results["right item"][0])[:12]
    print(
        "  highest:", [(rows[i].kind, round(float(results["right item"][0][i]), 2)) for i in seen]
    )


if __name__ == "__main__":
    main()
