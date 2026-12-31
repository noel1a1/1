"""Edited copies of an earlier photo go to a person. No downloaded model is needed."""

import io

import numpy as np
import pytest
from PIL import Image, ImageDraw, ImageOps

from adrian.domain.models import Action, Flag
from adrian.models.photo_copy import copy_score, details
from adrian.storage.store import Store


def scene(seed):
    """A made-up photo full of shapes, so there are details to match."""
    rng = np.random.default_rng(seed)
    image = Image.new("RGB", (400, 400), tuple(int(c) for c in rng.integers(90, 200, 3)))
    draw = ImageDraw.Draw(image)
    for _ in range(60):
        x, y, w, h = (int(v) for v in rng.integers(0, 360, 4))
        colour = tuple(int(c) for c in rng.integers(0, 255, 3))
        draw.rectangle((x, y, x + w // 6 + 6, y + h // 6 + 6), fill=colour)
    return image


def jpeg(image, quality=90):
    out = io.BytesIO()
    image.save(out, "JPEG", quality=quality)
    return out.getvalue()


EDITS = {
    "cropped": lambda p: p.crop((40, 20, 400, 380)),
    "mirrored": ImageOps.mirror,
    "smaller": lambda p: p.resize((310, 310)),
    "turned": lambda p: p.rotate(5),
}


@pytest.mark.parametrize("name", EDITS)
def test_edited_copies_line_up(name):
    assert copy_score(EDITS[name](scene(1)), [details(scene(2)), details(scene(1))]) > 0.9


def test_different_photos_do_not():
    assert copy_score(scene(1), [details(scene(s)) for s in range(2, 8)]) < 0.5


@pytest.mark.parametrize("blank", ["white", "black"])
def test_blank_photos_never_match(blank):
    image = Image.new("RGB", (400, 400), blank)
    assert copy_score(image, [details(image)]) == 0


@pytest.mark.parametrize("name", EDITS)
def test_rule_06_an_edited_copy_for_another_order_goes_to_a_person(world, name):
    assert world.send(photo=jpeg(scene(1))).action is Action.REFUND
    result = world.send(order_id="DK-1002", photo=jpeg(EDITS[name](scene(1)), 60))
    assert result.action is Action.ESCALATE
    assert Flag.REUSED_PHOTO in result.evidence.flags
    assert len(world.shop.calls) == 1


def test_a_new_photo_for_another_order_is_fine(world):
    world.send(photo=jpeg(scene(1)))
    result = world.send(order_id="DK-1002", photo=jpeg(scene(2)))
    assert Flag.REUSED_PHOTO not in result.evidence.flags


def test_the_same_photo_again_for_the_same_order_is_fine(world):
    world.send("something is bad", photo=jpeg(scene(1)))
    result = world.send(photo=jpeg(EDITS["cropped"](scene(1))))
    assert Flag.REUSED_PHOTO not in result.evidence.flags


def test_rule_04_a_broken_copy_check_never_pays(world):
    class Broken:
        def describe(self, photo):
            raise RuntimeError("down")

    world.copies = Broken()
    result = world.send()
    assert result.action is Action.ESCALATE and Flag.MODEL_FAILURE in result.evidence.flags
    assert not world.shop.calls


def test_rule_08_photos_of_other_companies_are_never_compared(world, tmp_path):
    world.send(photo=jpeg(scene(1)))
    other = Store(f"sqlite:///{tmp_path / 'test.db'}", "someone-else")
    assert world.store.photos_of_other_orders("DK-9999")
    assert other.photos_of_other_orders("DK-9999") == []
