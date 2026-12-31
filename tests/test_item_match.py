"""Comparing a customer's photo with the catalogue photo. No downloaded model is needed."""

import numpy as np
import pytest
import yaml

from adrian.domain.models import Action
from adrian.integrations.demo_store import DemoStore
from adrian.models.item_match import ItemMatcher
from adrian.settings import ROOT


def vectors(count):
    found = np.random.default_rng(0).normal(size=(count, 512)).astype(np.float32)
    return found / np.linalg.norm(found, axis=1, keepdims=True)


def test_the_same_photo_matches_and_unrelated_ones_do_not(company):
    matcher, photos, limit = ItemMatcher(), vectors(50), company.thresholds.item_match_score
    assert (matcher.score(photos, photos) >= limit).all()
    assert (matcher.score(photos[:-1], photos[1:]) < limit).all()


def test_a_broken_vector_never_counts_as_a_match(company):
    broken = np.full((1, 512), np.nan, dtype=np.float32)
    assert not ItemMatcher().score(broken, vectors(1))[0] >= company.thresholds.item_match_score


def test_products_that_can_be_paid_automatically_have_a_catalogue_photo(company):
    shop = DemoStore(company.tenant_id)
    orders = [o for c in shop.customers() for o in shop.orders_for(c)]
    limit = company.payouts.auto_limit_rupees * 100
    payable = company.payouts.categories
    needed = {o.product for o in orders if o.amount_paise <= limit and o.category in payable}
    assert needed <= shop.catalogue_photos().keys()


def test_every_catalogue_photo_is_credited():
    folder = ROOT / "data" / "demo"
    text = (folder / "catalogue.yaml").read_text(encoding="utf-8")
    listed = {row["file"]: row["listing"] for row in yaml.safe_load(text)["photos"]}
    assert listed.keys() == {f.name for f in (folder / "catalogue").iterdir()}
    assert all(listed.values())
    assert "Amazon Berkeley Objects" in text and "CC BY 4.0" in text


@pytest.mark.parametrize("order", [{}, {"customer_id": "C-02", "order_id": "DK-1005"}])
def test_rule_04_no_catalogue_photo_goes_to_a_person(world, order):
    world.vision.result = KeyError("no catalogue photo")
    assert world.send(**order).action is Action.ESCALATE
    assert world.shop.calls == []
