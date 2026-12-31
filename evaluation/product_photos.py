"""A balanced sample of REAL catalogue photos (Amazon Berkeley Objects), kept on disk.

Up to 90 products of each type, so phone cases (44% of the data) cannot dominate. A product's
photos all stay in one split, chosen by a hash of its ID. Listings that share a main photo count
as one product.
"""

import csv
import gzip
import hashlib
import io
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import pyarrow.parquet as pq
from PIL import Image

from adrian.datasets.sources import datasets_dir

PER_TYPE, SPLITS = 90, ("train", "validation", "test")


@dataclass(frozen=True)
class Product:
    item_id: str
    kind: str  # such as "cellular phone case"
    split: str
    main: str  # photo IDs
    other: str | None

    def photo(self, other: bool = False) -> Image.Image:
        path = _folder() / f"{self.other if other else self.main}.jpg"
        return Image.open(path).convert("RGB")


def _folder() -> Path:
    return datasets_dir() / "product_photos"


def _source() -> Path:
    return datasets_dir() / "amazon_berkeley_objects"


def _order(text: str) -> int:
    return int(hashlib.sha256(text.encode()).hexdigest(), 16)


def products() -> list[Product]:
    columns = ["item_id", "product_type", "main_image_id", "other_image_ids"]
    groups, seen = defaultdict(list), set()
    for file in sorted(_source().glob("listings-*.parquet")):
        for row in pq.read_table(file, columns=columns).to_pylist():
            main = row["main_image_id"]
            if main and main not in seen and row["product_type"]:
                seen.add(main)
                groups[row["product_type"]].append(row)
    found, used = [], set()
    for kind, rows in sorted(groups.items()):
        rows.sort(key=lambda r: _order(r["main_image_id"]))
        if len(rows) < PER_TYPE:
            continue
        for place, row in enumerate(rows[:PER_TYPE]):
            # A photo can appear in two listings. Using each once keeps the splits apart.
            spare = [i for i in row["other_image_ids"] or [] if i not in seen and i not in used]
            other = spare[0] if spare else None
            used.add(other)
            name = kind.replace("_", " ").lower()
            split = SPLITS[place * 3 // PER_TYPE]
            found.append(Product(row["item_id"], name, split, row["main_image_id"], other))
    return found


def load() -> list[Product]:
    """The sample, copying its photos out of the 3 GB download the first time."""
    chosen, folder = products(), _folder()
    folder.mkdir(parents=True, exist_ok=True)
    wanted = {i for p in chosen for i in (p.main, p.other) if i}
    missing = {i for i in wanted if not (folder / f"{i}.jpg").exists()}
    if missing:
        with gzip.open(_source() / "images.csv.gz", "rt", encoding="utf-8") as handle:
            paths = {f"images/small/{r['path']}": r["image_id"] for r in csv.DictReader(handle)}
        for file in sorted(_source().glob("images_small-*.parquet")):
            for batch in pq.ParquetFile(file).iter_batches(1000, columns=["path", "image"]):
                for path, image in zip(batch["path"].to_pylist(), batch["image"], strict=True):
                    name = paths.get(path)
                    if name in missing:
                        photo = Image.open(io.BytesIO(image["bytes"].as_py())).convert("RGB")
                        photo.save(folder / f"{name}.jpg", quality=95)
                        missing.discard(name)
        chosen = [p for p in chosen if p.main not in missing]
    return chosen


if __name__ == "__main__":
    sample = load()
    kinds = sorted({p.kind for p in sample})
    print(len(sample), "products,", len(kinds), "types,", sum(p.other is not None for p in sample))
    print(kinds)
