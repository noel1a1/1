"""Recognises an edited copy of an earlier photo by lining the two up.

SIFT finds small, distinctive details in each photo. If one photo is a copy, many details match
and a single shift, turn and resize maps them all onto the other photo. The pixels must then
agree as well: two honest photos of the same product share details but not the whole picture.
"""

from collections.abc import Callable, Sequence
from dataclasses import dataclass

import cv2
import numpy as np
from PIL import Image

from adrian.settings import Thresholds

SIDE = 384
MIN_DETAILS = 8


@dataclass(frozen=True)
class Details:
    grey: np.ndarray
    points: np.ndarray
    marks: np.ndarray | None


def details(photo: Image.Image, mirrored: bool = False) -> Details:
    small = photo.convert("L")
    small.thumbnail((SIDE, SIDE))
    grey = np.asarray(small)
    if mirrored:
        grey = np.ascontiguousarray(grey[:, ::-1])
    points, marks = cv2.SIFT_create(nfeatures=500, contrastThreshold=0.02).detectAndCompute(
        grey, None
    )
    return Details(grey, np.float32([p.pt for p in points]).reshape(-1, 2), marks)


def alignment(new: Details, old: Details) -> float:
    """How well the pixels agree once lined up: 1 is a perfect copy, 0 or less is unrelated."""
    if min(len(new.points), len(old.points)) < MIN_DETAILS:
        return 0.0
    pairs = cv2.BFMatcher(cv2.NORM_L2).knnMatch(new.marks, old.marks, k=2)
    good = [p[0] for p in pairs if len(p) == 2 and p[0].distance < 0.8 * p[1].distance]
    if len(good) < MIN_DETAILS:
        return 0.0
    cv2.setRNGSeed(0)  # the same two photos always get the same answer
    move, fits = cv2.estimateAffinePartial2D(
        new.points[[m.queryIdx for m in good]],
        old.points[[m.trainIdx for m in good]],
        method=cv2.RANSAC,
        ransacReprojThreshold=3,
    )
    if move is None or fits.sum() < MIN_DETAILS:
        return 0.0
    size = old.grey.shape[1], old.grey.shape[0]
    moved = cv2.warpAffine(new.grey, move, size)
    covered = cv2.warpAffine(np.full_like(new.grey, 255), move, size) == 255
    if covered.mean() < 0.3:  # a small shared logo is not a copied photo
        return 0.0
    a, b = moved[covered].astype(float), old.grey[covered].astype(float)
    if min(a.std(), b.std()) < 1:
        return 0.0
    return float(np.corrcoef(a, b)[0, 1])


def copy_score(new: Image.Image, earlier: list[Details]) -> float:
    """The best alignment with any earlier photo, as it is or mirrored."""
    both = details(new), details(new, mirrored=True)
    return max((alignment(side, old) for old in earlier for side in both), default=0.0)


class PhotoCopyFinder:
    """CLIP shortlists the most similar earlier photos; only those are lined up in detail."""

    def __init__(self, vector: Callable[[Image.Image], np.ndarray], thresholds: Thresholds):
        self._vector, self._t = vector, thresholds

    def describe(self, photo: Image.Image) -> bytes:
        return self._vector(photo).astype(np.float32).tobytes()

    def is_copy(
        self,
        photo: Image.Image,
        description: bytes,
        earlier: Sequence[tuple[str, bytes]],
        fetch: Callable[[str], Image.Image],
    ) -> bool:
        """`earlier` holds (photo hash, description). `fetch` opens a photo by its hash."""
        if not earlier:
            return False
        table = np.stack([np.frombuffer(d, np.float32) for _, d in earlier])
        nearest = np.argsort(-(table @ np.frombuffer(description, np.float32)))
        shortlist = [earlier[i][0] for i in nearest[: self._t.photo_copy_shortlist]]
        score = copy_score(photo, [details(fetch(name)) for name in shortlist])
        return not score < self._t.photo_copy_score  # a broken NaN score counts as a copy
