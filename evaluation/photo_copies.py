"""How well can ADRIAN recognise an edited copy of an earlier photo?

    uv run --env-file .env python -m evaluation.photo_copies validation   # choose
    uv run --env-file .env python -m evaluation.photo_copies test         # report once

REAL catalogue photos (Amazon Berkeley Objects) with edits made by this script. Rule fixed before
any score was seen: catch the most copies while wrongly flagging at most 1% of innocent photos,
each compared with 1,000 earlier photos.
"""

import io
import sys

import numpy as np
import open_clip
import pyarrow.parquet as pq
import torch
from PIL import Image, ImageDraw, ImageEnhance, ImageOps
from scipy.fft import dctn
from scipy.stats import binomtest

from adrian.datasets.sources import datasets_dir

EARLIER, EDITED, INNOCENT, MOST_FALSE = 1000, 200, 1000, 0.01


def fingerprint(photo: Image.Image) -> int:
    """64 yes/no answers about the broad pattern of light and dark. Small edits barely move it."""
    grey = np.asarray(photo.convert("L").resize((32, 32), Image.Resampling.LANCZOS), dtype=float)
    waves = dctn(grey, norm="ortho")[:8, :8].ravel()  # slow waves: the broad pattern
    middle = np.median(waves[1:])  # the first wave is only overall brightness
    return sum(1 << i for i, high in enumerate(waves > middle) if high)


def fingerprints(photo: Image.Image) -> tuple[int, int]:
    """The photo as it is and mirrored, because flipping is the easiest disguise."""
    return fingerprint(photo), fingerprint(ImageOps.mirror(photo))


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


def photos(part):
    """Different files for validation and test, without exact repeats."""
    folder = datasets_dir() / "amazon_berkeley_objects"
    name = {"validation": "00000", "test": "00012"}[part]
    file = pq.ParquetFile(folder / f"images_small-train-{name}.parquet")
    rows = file.read_row_group(0, columns=["image"])["image"].to_pylist()
    found, seen = [], set()
    for i in np.random.default_rng(0).permutation(len(rows)):
        photo = Image.open(io.BytesIO(rows[i]["bytes"])).convert("RGB")
        if min(photo.size) >= 100 and photo.tobytes() not in seen:
            seen.add(photo.tobytes())
            found.append(photo)
        if len(found) == EARLIER + INNOCENT:
            return found[:EARLIER], found[EARLIER:]
    raise SystemExit("not enough photos")


def main():
    part = sys.argv[1]
    if part == "test" and not CHOSEN:
        sys.exit("no method has been chosen on validation yet")
    earlier, innocent = photos(part)
    copies = {name: [edit(p) for p in earlier[:EDITED]] for name, edit in EDITS.items()}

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

    def hashes(items):
        return np.array([fingerprints(p) for p in items], dtype=np.uint64)

    known_hash, known_meaning = hashes(earlier), meaning(earlier)

    def by_hash(items):
        """Smallest difference to any earlier photo, as it is or mirrored."""
        both = [
            np.bitwise_count(hashes(items)[:, side, None] ^ known_hash[None, :, 0])
            for side in (0, 1)
        ]
        return np.minimum(*both).min(1).astype(float)

    def by_meaning(items):
        return 1 - (meaning(items) @ known_meaning.T).max(1)

    print(f"REAL catalogue photos, {part}: {EARLIER} earlier, {INNOCENT} innocent")
    for name, measure, steps in (
        ("perceptual hash", by_hash, np.arange(0, 21, 1)),
        ("CLIP similarity", by_meaning, np.arange(0, 0.31, 0.01)),
    ):
        clean = measure(innocent)
        far = {edit: measure(items) for edit, items in copies.items()}
        every = np.concatenate(list(far.values()))
        if part == "validation":
            for at in steps:
                print(f"  {name} <= {at:.2f}: ", end="")
                print(f"copies {(every <= at).mean():.0%}, innocent {(clean <= at).mean():.1%}")
        allowed = [at for at in steps if (clean <= at).mean() <= MOST_FALSE]
        limit = CHOSEN[name] if part == "test" else (max(allowed) if allowed else None)
        if limit is None:
            print(f"{name}: no limit keeps false flags at 1%")
            continue
        wrong = int((clean <= limit).sum())
        low, high = binomtest(wrong, len(clean)).proportion_ci()
        print(f"{name} at {limit:.2f}: copies caught {(every <= limit).mean():.0%} of {len(every)}")
        print(f"  innocent flagged {wrong} of {len(clean)} (95% {low:.1%} to {high:.1%})")
        for edit, distance in far.items():
            caught = int((distance <= limit).sum())
            low, high = binomtest(caught, len(distance)).proportion_ci()
            print(f"  {edit:26} {caught / len(distance):4.0%} ({low:.0%} to {high:.0%})")


# To be filled in from validation. Neither method was good enough, so the test has not been run.
CHOSEN: dict[str, float] = {}

if __name__ == "__main__":
    main()
