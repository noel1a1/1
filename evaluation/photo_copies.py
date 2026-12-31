"""How well can ADRIAN recognise an edited copy of an earlier photo?

    uv run --env-file .env python -m evaluation.photo_copies validation   # choose
    uv run --env-file .env python -m evaluation.photo_copies test         # report once

REAL catalogue photos with edits made by this script. CLIP shortlists the most similar of 1,000
earlier photos, then details are lined up. Rule fixed before any score was seen: catch the most
copies while flagging at most 1% of innocent photos, counting two kinds together: other products,
and a different photo of a product that is already on file.
"""

import io
import sys
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import open_clip
import torch
from PIL import Image, ImageDraw, ImageEnhance, ImageOps
from scipy.stats import binomtest

from adrian.models.photo_copy import copy_score, details
from adrian.settings import data_dir, load_company
from evaluation.product_photos import load

EARLIER, EDITED, INNOCENT, MOST_FALSE = 1000, 100, 400, 0.01
SHORTLISTS = (5, 10, 20)


def cut(photo, share):
    w, h = photo.size
    return photo.crop((int(w * share), int(h * share / 2), w, int(h * (1 - share / 2))))


def resave(photo, quality=35):
    out = io.BytesIO()
    photo.save(out, "JPEG", quality=quality)
    return Image.open(io.BytesIO(out.getvalue())).convert("RGB")


def write_on(photo):
    copy = photo.copy()
    w, h = copy.size
    ImageDraw.Draw(copy).rectangle((0, int(h * 0.85), int(w * 0.6), h), fill=(200, 30, 30))
    return copy


EDITS = {
    "saved again, low quality": resave,
    "half size": lambda p: p.resize((max(p.width // 2, 1), max(p.height // 2, 1))),
    "brighter": lambda p: ImageEnhance.Brightness(p).enhance(1.35),
    "mirrored": ImageOps.mirror,
    "cropped 10%": lambda p: cut(p, 0.10),
    "cropped 25%": lambda p: cut(p, 0.25),
    "turned 5 degrees": lambda p: p.rotate(5, fillcolor=(255, 255, 255)),
    "banner on a corner": write_on,
    "cropped, brighter, saved": lambda p: resave(
        ImageEnhance.Brightness(cut(p, 0.10)).enhance(1.2)
    ),
}


def main():
    part = sys.argv[1]
    if part not in ("validation", "test"):
        sys.exit("say validation or test")
    chosen = [p for p in load() if p.split == part]
    order = np.random.default_rng(0).permutation(len(chosen))
    chosen = [chosen[i] for i in order]
    known, rest = chosen[:EARLIER], chosen[EARLIER:]
    earlier = [p.photo() for p in known]
    groups = {name: [edit(p) for p in earlier[:EDITED]] for name, edit in EDITS.items()}
    groups["INNOCENT other product"] = [p.photo() for p in rest[:INNOCENT]]
    groups["INNOCENT same product"] = [p.photo(other=True) for p in known if p.other][:INNOCENT]

    model, _, prepare = open_clip.create_model_and_transforms(
        "ViT-B-32", pretrained="laion2b_s34b_b79k"
    )
    model.eval()

    @torch.inference_mode()
    def meaning(items):
        parts = [
            model.encode_image(torch.stack([prepare(p) for p in items[i : i + 64]]))
            for i in range(0, len(items), 64)
        ]
        table = torch.cat(parts).numpy()
        return table / np.linalg.norm(table, axis=1, keepdims=True)

    known_meaning = meaning(earlier)
    ranks = {name: np.argsort(-(meaning(g) @ known_meaning.T), 1) for name, g in groups.items()}
    print(f"REAL catalogue photos, {part}: {EARLIER} earlier")
    where = np.arange(EDITED)[:, None]
    for size in SHORTLISTS:
        found = np.mean([(ranks[n][:, :size] == where).any(1).mean() for n in EDITS])
        print(f"  the original is in CLIP's top {size}: {found:.1%} of copies")
    company = load_company().thresholds
    size = company.photo_copy_shortlist
    prints = [details(p) for p in earlier]
    with ThreadPoolExecutor(6) as pool:  # OpenCV works outside Python's lock
        scores = {
            name: np.array(
                list(
                    pool.map(
                        lambda pair: copy_score(pair[0], [prints[i] for i in pair[1][:size]]),
                        zip(g, ranks[name], strict=True),
                    )
                )
            )
            for name, g in groups.items()
        }
    clean = np.concatenate([v for k, v in scores.items() if k.startswith("INNOCENT")])
    copied = np.concatenate([v for k, v in scores.items() if not k.startswith("INNOCENT")])
    limit = company.photo_copy_score
    if part == "validation":
        steps = [round(float(at), 2) for at in np.arange(0.5, 1.0, 0.05)] + [0.97, 0.99]
        for at in steps:
            print(f"  score >= {at:.2f}: copies {(copied >= at).mean():.0%}, ", end="")
            print(f"innocent {(clean >= at).mean():.2%}")
        limit = min((at for at in steps if (clean >= at).mean() <= MOST_FALSE), default=1.01)
        print("rule picks", limit)
    print(f"at {limit}: copies caught {(copied >= limit).mean():.0%} of {len(copied)}")
    for name, values in scores.items():
        hit = int((values >= limit).sum())
        low, high = binomtest(hit, len(values)).proportion_ci()
        print(f"  {name:26} {hit:3} of {len(values)} ({low:.1%} to {high:.1%})")
    sheet = [
        (values[i], groups[name][i], earlier[ranks[name][i][0]])
        for name, values in scores.items()
        if name.startswith("INNOCENT")
        for i in np.flatnonzero(values >= 0.8)
    ]
    page = Image.new("RGB", (8 * 210, 8 * 110), "white")  # pairs to check by eye
    for place, (_, new, old) in enumerate(sheet[:32] + sheet[-32:] if len(sheet) > 64 else sheet):
        for side, photo in enumerate((new, old)):
            small = photo.copy()
            small.thumbnail((100, 100))
            page.paste(small, (place % 8 * 210 + side * 102, place // 8 * 110))
    page.save(data_dir() / f"photo_copies_{part}.png")


if __name__ == "__main__":
    main()
