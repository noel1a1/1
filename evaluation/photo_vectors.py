"""CLIP's reading of every sample photo, kept on disk so experiments take seconds."""

from concurrent.futures import ThreadPoolExecutor

import numpy as np
import open_clip
import torch

from evaluation.product_photos import Product, _folder, load


def photo_vectors(sample: list[Product] | None = None) -> dict[str, np.ndarray]:
    path = _folder() / "vectors.npz"
    if not path.exists():
        names = sorted({i for p in sample or load() for i in (p.main, p.other) if i})
        names = [n for n in names if (_folder() / f"{n}.jpg").exists()]
        model, _, prepare = open_clip.create_model_and_transforms(
            "ViT-B-32", pretrained="laion2b_s34b_b79k"
        )
        model.eval()

        def read(name):
            with Product("", "", "", name, None).photo() as photo:
                return prepare(photo)

        table = []
        with torch.inference_mode(), ThreadPoolExecutor(4) as pool:
            for i in range(0, len(names), 64):
                batch = torch.stack(list(pool.map(read, names[i : i + 64])))
                found = model.encode_image(batch)
                table.append((found / found.norm(dim=-1, keepdim=True)).numpy())
        np.savez(path, names=names, vectors=np.concatenate(table))
    saved = np.load(path)
    return dict(zip(saved["names"].tolist(), saved["vectors"], strict=True))


if __name__ == "__main__":
    print(len(photo_vectors()), "photos read")
