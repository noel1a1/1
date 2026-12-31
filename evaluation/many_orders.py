"""A pretend shop with as many orders as a load test needs, and a log of every payment."""

import sqlalchemy as sa

from adrian.integrations.demo_store import DemoStore

PER_CUSTOMER = 5
meta = sa.MetaData()
payments = sa.Table("load_payments", meta, sa.Column("order_id", sa.String, index=True))


class ManyOrders(DemoStore):
    """Every payment is written down with no check, so that a double one would show."""

    def __init__(self, tenant_id: str, count: int, engine: sa.Engine | None = None):
        super().__init__(tenant_id)
        mug = self._orders["DK-1001"]
        self._engine = engine
        self._orders = {
            f"L-{n}": mug.model_copy(
                update={"order_id": f"L-{n}", "customer_id": f"P-{n // PER_CUSTOMER}"}
            )
            for n in range(count)
        }

    def refund(self, order, amount_paise, idempotency_key):
        if self._engine is not None:
            with self._engine.begin() as db:
                db.execute(sa.insert(payments).values(order_id=order.order_id))
        return super().refund(order, amount_paise, idempotency_key)
