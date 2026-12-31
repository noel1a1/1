"""What ADRIAN needs from any store platform."""

from typing import Protocol

from PIL import Image

from adrian.domain.models import Order


class IntegrationError(RuntimeError):
    """The store did not confirm the request. Whether it took effect may be unknown."""


class StoreAdapter(Protocol):
    simulated: bool  # True only when no real money can move

    def catalogue_photos(self) -> dict[str, Image.Image]: ...

    def orders_for(self, customer_id: str) -> list[Order]: ...

    def get_order(self, customer_id: str, order_id: str) -> Order | None: ...

    def refund(self, order: Order, amount_paise: int, idempotency_key: str) -> str: ...

    def replace(self, order: Order, idempotency_key: str) -> str: ...
