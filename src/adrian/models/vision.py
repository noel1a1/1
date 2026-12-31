"""Photo checks with CLIP: is damage visible, and is it the item that was ordered?

CLIP places photos and sentences in one shared space, so damage can be scored against sentences
such as "a broken mug" without any training on our products. The item is compared with the shop's
catalogue photo instead, because words cannot tell two mugs apart.
"""

import numpy as np
import open_clip
import torch
from PIL import Image

from adrian.domain.models import PhotoCheck
from adrian.models.item_match import ItemMatcher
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
    def __init__(self, thresholds: Thresholds, catalogue: dict[str, Image.Image]):
        self._t = thresholds
        self._matcher = ItemMatcher()
        self._sides: dict[str, torch.Tensor] = {}
        self._model, _, self._prepare = open_clip.create_model_and_transforms(
            "ViT-B-32", pretrained="laion2b_s34b_b79k"
        )
        self._model.eval()
        self._tokens = open_clip.get_tokenizer("ViT-B-32")
        self._catalogue = {name: self.vector(photo) for name, photo in catalogue.items()}

    def _text(self, prompts: list[str]) -> torch.Tensor:
        features = self._model.encode_text(self._tokens(prompts))
        return features / features.norm(dim=-1, keepdim=True)

    @torch.inference_mode()
    def vector(self, photo: Image.Image) -> np.ndarray:
        """The photo's place in CLIP's shared space, for finding similar photos."""
        image = self._model.encode_image(self._prepare(photo).unsqueeze(0))[0]
        return (image / image.norm()).numpy()

    def _damage_sides(self, product: str) -> torch.Tensor:
        """The meaning of "damaged" and "intact" for this product, worked out once."""
        if product not in self._sides:
            sides = [
                self._text([p.format(product) for p in side]).mean(0) for side in (DAMAGED, INTACT)
            ]
            self._sides[product] = torch.stack([side / side.norm() for side in sides])
        return self._sides[product]

    @torch.inference_mode()
    def damage(self, vector: np.ndarray, product: str) -> float:
        """How much closer the photo is to "a broken mug" than to "an intact mug", 0 to 1."""
        fit = torch.from_numpy(vector) @ self._damage_sides(product).T
        return (self._model.logit_scale.exp() * fit).softmax(-1)[0].item()

    def check(self, photo: Image.Image, product: str) -> PhotoCheck:
        """Fails when the shop has no catalogue photo, which sends the claim to a person."""
        expected = self._catalogue[product]
        usable = (
            min(photo.size) >= self._t.photo_min_side_px
            and sharpness(photo) >= self._t.photo_min_sharpness
        )
        vector = self.vector(photo)
        return PhotoCheck(
            usable=usable,
            damage_score=self.damage(vector, product),
            item_match_score=float(self._matcher.score(vector, expected)[0]),
        )
