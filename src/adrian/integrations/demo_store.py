"""The fictional store. Refunds and replacements are simulated; no money moves."""

from datetime import date, timedelta
from pathlib import Path

import yaml
from PIL import Image

from adrian.domain.models import Order
from adrian.settings import ROOT


class DemoStore:
    simulated = True

    def __init__(self, tenant_id: str, path: Path | None = None, today: date | None = None):
        path = path or ROOT / "data" / "demo" / "orders.yaml"
        today = today or date.today()
        self._orders: dict[str, Order] = {}
        for row in yaml.safe_load(path.read_text(encoding="utf-8"))["orders"]:
            days = row.pop("delivered_days_ago")
            rupees = row.pop("amount_rupees")
            order = Order(
                tenant_id=tenant_id,
                amount_paise=rupees * 100,
                delivered_on=None if days is None else today - timedelta(days=days),
                **row,
            )
            self._orders[order.order_id] = order
        self._done: dict[str, str] = {}

    def catalogue_photos(self) -> dict[str, Image.Image]:
        """The shop's own photo of each product that has one."""
        folder = ROOT / "data" / "demo"
        rows = yaml.safe_load((folder / "catalogue.yaml").read_text(encoding="utf-8"))["photos"]
        return {
            row["product"]: Image.open(folder / "catalogue" / row["file"]).convert("RGB")
            for row in rows
        }

    def orders_for(self, customer_id: str) -> list[Order]:
        return [o for o in self._orders.values() if o.customer_id == customer_id]

    def customers(self) -> list[str]:
        return sorted({o.customer_id for o in self._orders.values()})

    def get_order(self, customer_id: str, order_id: str) -> Order | None:
        order = self._orders.get(order_id)
        return order if order and order.customer_id == customer_id else None

    def refund(self, order: Order, amount_paise: int, idempotency_key: str) -> str:
        if amount_paise != order.amount_paise:
            raise ValueError("refund must equal the order amount")
        return self._done.setdefault(idempotency_key, f"SIM-REFUND-{order.order_id}")

    def replace(self, order: Order, idempotency_key: str) -> str:
        return self._done.setdefault(idempotency_key, f"SIM-REPLACE-{order.order_id}")
