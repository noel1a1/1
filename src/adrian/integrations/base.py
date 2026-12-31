"""What ADRIAN needs from any store platform. The Phase 6 Shopify adapter will fit this too."""

from typing import Protocol

from PIL import Image

from adrian.domain.models import Order


class IntegrationError(RuntimeError):
    """The store did not confirm the request. Whether it took effect may be unknown."""


class StoreAdapter(Protocol):
    simulated: bool

    def catalogue_photos(self) -> dict[str, Image.Image]: ...

    def get_order(self, customer_id: str, order_id: str) -> Order | None: ...

    def refund(self, order: Order, amount_paise: int, idempotency_key: str) -> str: ...

    def replace(self, order: Order, idempotency_key: str) -> str: ...
