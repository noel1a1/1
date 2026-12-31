"""Zero-shot photo check with CLIP.

CLIP places photos and sentences in one shared space, so a photo can be scored against
sentences such as "a broken mug" without any training on our products.
"""

import numpy as np
import open_clip
import torch
from PIL import Image

from adrian.domain.models import PhotoCheck
from adrian.settings import Thresholds

DAMAGED = (
    "a photo of a broken {}",
    "a photo of a cracked {}",
    "a photo of a smashed {} in pieces",
    "a photo of a damaged {}",
)
INTACT = (
    "a photo of an intact {}",
    "a photo of a brand new {}",
    "a photo of a {} in perfect condition",
    "a photo of an undamaged {}",
)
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


def sharpness(photo: Image.Image) -> float:
    """Variance of the Laplacian: how strongly brightness changes. Low means blurry."""
    grey = photo.convert("L")
    grey.thumbnail((512, 512))
    a = np.asarray(grey, dtype=np.float32)
    if min(a.shape) < 3:
        return 0.0
    lap = a[:-2, 1:-1] + a[2:, 1:-1] + a[1:-1, :-2] + a[1:-1, 2:] - 4 * a[1:-1, 1:-1]
    return float(lap.var())


class ClipPhotoModel:
    def __init__(self, thresholds: Thresholds, products: list[str]):
        self._t = thresholds
        self._products = products
        self._model, _, self._prepare = open_clip.create_model_and_transforms(
            "ViT-B-32", pretrained="laion2b_s34b_b79k"
        )
        self._model.eval()
        self._tokens = open_clip.get_tokenizer("ViT-B-32")

    def _text(self, prompts: list[str]) -> torch.Tensor:
        features = self._model.encode_text(self._tokens(prompts))
        return features / features.norm(dim=-1, keepdim=True)

    @torch.inference_mode()
    def vector(self, photo: Image.Image) -> np.ndarray:
        """The photo's place in CLIP's shared space, for finding similar photos."""
        image = self._model.encode_image(self._prepare(photo).unsqueeze(0))[0]
        return (image / image.norm()).numpy()

    def check(self, photo: Image.Image, product: str) -> PhotoCheck:
        usable = (
            min(photo.size) >= self._t.photo_min_side_px
            and sharpness(photo) >= self._t.photo_min_sharpness
        )
        with torch.inference_mode():
            image = self._model.encode_image(self._prepare(photo).unsqueeze(0))
            image = image / image.norm(dim=-1, keepdim=True)
            scale = self._model.logit_scale.exp()

            groups = [
                self._text([p.format(product) for p in side]).mean(0) for side in (DAMAGED, INTACT)
            ]
            sides = torch.stack([g / g.norm() for g in groups])
            damage = (scale * image @ sides.T).softmax(-1)[0, 0].item()

            others = [f"a photo of a {p}" for p in self._products if p != product]
            names = self._text([f"a photo of a {product}", *others, *NOT_THE_ITEM])
            match = (scale * image @ names.T).softmax(-1)[0, 0].item()
        return PhotoCheck(usable=usable, damage_score=damage, item_match_score=match)
