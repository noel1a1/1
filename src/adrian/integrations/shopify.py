"""Shopify, for a development store only.

Rule 15 is checked in code: the store must say it is a development store, and each order must be
marked as a test, or nothing is refunded. Written against Admin API 2026-10.
https://shopify.dev/docs/api/admin-graphql/2026-10

An ADRIAN order is one line of a Shopify order, for example SH-1001-22. Automatic replacement is
left out: Shopify offers no repeat-safe way to make one, and it would need the customer's address.
"""

import base64
import hashlib
import hmac
import io
import threading
import time
import uuid
from datetime import datetime
from decimal import Decimal

import httpx
from PIL import Image

from adrian.domain.models import Category, Order
from adrian.integrations.base import IntegrationError
from adrian.integrations.calls import Caller

VERSION = "2026-10"
_LINE = """id title refundableQuantity product { productType }"""
_ORDER = f"""id test customer {{ id }}
  fulfillments(first: 10) {{ deliveredAt }}
  lineItems(first: 50) {{ nodes {{ {_LINE} }} }}"""
STORE = "query Store { shop { plan { partnerDevelopment } } }"
ORDER = f"query Order($id: ID!) {{ order(id: $id) {{ {_ORDER} }} }}"
ORDERS = f"""query Orders($q: String!) {{
  orders(first: 25, query: $q, sortKey: CREATED_AT, reverse: true) {{ nodes {{ {_ORDER} }} }} }}"""
MONEY = """query Money($id: ID!, $lines: [RefundLineItemInput!]!) { order(id: $id) {
  suggestedRefund(refundLineItems: $lines) {
    amountSet { shopMoney { amount currencyCode } }
    suggestedTransactions { gateway parentTransaction { id }
      amountSet { shopMoney { amount } } } } } }"""
REFUND = """mutation Refund($input: RefundInput!, $key: String!) {
  refundCreate(input: $input) @idempotent(key: $key) {
    refund { id } userErrors { field message } } }"""
PHOTOS = """query Photos { products(first: 50) { nodes { title
  featuredMedia { preview { image { url } } } } } }"""


class NotATestStore(RuntimeError):
    """The store takes real money, so ADRIAN refuses to use it."""


def _number(gid: str) -> str:
    return gid.rsplit("/", 1)[-1]


def _paise(amount: str) -> int:
    return int((Decimal(amount) * 100).to_integral_value())


class ShopifyStore:
    def __init__(
        self,
        tenant_id: str,
        domain: str,
        client_id: str,
        client_secret: str,
        client: httpx.Client | None = None,
        caller: Caller | None = None,
        clock=time.time,
    ):
        if not domain.endswith(".myshopify.com") or "/" in domain:
            raise ValueError("the shop must be a myshopify.com address")
        if not (client_id and client_secret):
            raise ValueError("SHOPIFY_CLIENT_ID and SHOPIFY_CLIENT_SECRET are not set")
        self._tenant, self._base = tenant_id, f"https://{domain}/admin"
        self._id, self._secret = client_id, client_secret
        self._client = client or httpx.Client(timeout=httpx.Timeout(10, connect=5))
        self._caller, self._clock = caller or Caller(self._client), clock
        self._token, self._expires, self._lock = "", 0.0, threading.Lock()
        if not self._ask(STORE)["shop"]["plan"]["partnerDevelopment"]:
            raise NotATestStore("this is not a development store")
        self.simulated = True

    # Talking to Shopify
    def _get_token(self, refused: str = "") -> str:
        with self._lock:
            stale = self._clock() > self._expires - 300 or self._token == refused
            if stale:
                form = {
                    "grant_type": "client_credentials",
                    "client_id": self._id,
                    "client_secret": self._secret,
                }
                answer = self._caller.post(f"{self._base}/oauth/access_token", data=form)
                if answer.status_code != 200:
                    raise IntegrationError(f"Shopify refused the app: {answer.status_code}")
                reply = answer.json()
                self._token = reply["access_token"]
                self._expires = self._clock() + reply["expires_in"]
            return self._token

    def _ask(self, query: str, **variables) -> dict:
        body, token = {"query": query, "variables": variables}, self._get_token()
        for last in (False, False, True):
            answer = self._caller.post(
                f"{self._base}/api/{VERSION}/graphql.json",
                json=body,
                headers={"X-Shopify-Access-Token": token},
            )
            if answer.status_code == 401 and not last:
                token = self._get_token(refused=token)  # it expired or was withdrawn
                continue
            if answer.status_code != 200:
                raise IntegrationError(f"Shopify answered {answer.status_code}")
            reply = answer.json()
            codes = {e.get("extensions", {}).get("code") for e in reply.get("errors", [])}
            if codes & {"THROTTLED", "IDEMPOTENCY_CONCURRENT_REQUEST"} and not last:
                time.sleep(1)
                continue
            if reply.get("errors") or not reply.get("data"):
                raise IntegrationError(f"Shopify could not answer: {sorted(map(str, codes))}")
            return reply["data"]
        raise IntegrationError("Shopify kept refusing")

    # Orders
    def _money(self, order_gid: str, line: dict) -> dict | None:
        """What Shopify itself would refund for this line, with tax and discounts worked out."""
        lines = [
            {
                "lineItemId": line["id"],
                "quantity": line["refundableQuantity"],
                "restockType": "NO_RESTOCK",
            }
        ]
        found = self._ask(MONEY, id=order_gid, lines=lines)["order"]["suggestedRefund"]
        return found and found | {"lines": lines}

    def _read(self, raw: dict, line_id: str | None = None) -> list[Order]:
        delivered = [f["deliveredAt"] for f in raw["fulfillments"] if f["deliveredAt"]]
        orders = []
        for line in raw["lineItems"]["nodes"]:
            if (line_id and _number(line["id"]) != line_id) or line["refundableQuantity"] < 1:
                continue
            money = self._money(raw["id"], line)
            paid = money["amountSet"]["shopMoney"] if money else None
            if not paid or paid["currencyCode"] != "INR" or _paise(paid["amount"]) <= 0:
                continue
            kind = ((line["product"] or {}).get("productType") or "").lower().replace(" ", "_")
            orders.append(
                Order(
                    tenant_id=self._tenant,
                    order_id=f"SH-{_number(raw['id'])}-{_number(line['id'])}",
                    customer_id=_number(raw["customer"]["id"]) if raw["customer"] else "none",
                    product=line["title"],
                    amount_paise=_paise(paid["amount"]),
                    delivered_on=datetime.fromisoformat(max(delivered)).date()
                    if delivered
                    else None,
                    in_stock=False,  # automatic replacement is left out, see above
                    category=Category(kind) if kind in set(Category) else Category.GENERAL,
                )
            )
        return orders

    def get_order(self, customer_id: str, order_id: str) -> Order | None:
        parts = order_id.split("-")
        if len(parts) != 3 or parts[0] != "SH" or not (parts[1] + parts[2]).isdigit():
            return None
        raw = self._ask(ORDER, id=f"gid://shopify/Order/{parts[1]}")["order"]
        found = self._read(raw, parts[2]) if raw and raw["test"] else []
        return next((o for o in found if o.customer_id == customer_id), None)

    def orders_for(self, customer_id: str) -> list[Order]:
        if not customer_id.isdigit():
            return []
        raws = self._ask(ORDERS, q=f"customer_id:{customer_id}")["orders"]["nodes"]
        found = [o for raw in raws if raw["test"] for o in self._read(raw)]
        return [o for o in found if o.customer_id == customer_id]

    def catalogue_photos(self) -> dict[str, Image.Image]:
        photos = {}
        for product in self._ask(PHOTOS)["products"]["nodes"]:
            picture = ((product["featuredMedia"] or {}).get("preview") or {}).get("image")
            if not picture or httpx.URL(picture["url"]).host != "cdn.shopify.com":
                continue
            answer = self._client.get(picture["url"], params={"width": 800})
            if answer.status_code == 200 and len(answer.content) < 10_000_000:
                photos[product["title"]] = Image.open(io.BytesIO(answer.content)).convert("RGB")
        return photos

    # Actions
    def refund(self, order: Order, amount_paise: int, idempotency_key: str) -> str:
        _, order_number, line_number = order.order_id.split("-")
        gid = f"gid://shopify/Order/{order_number}"
        raw = self._ask(ORDER, id=gid)["order"]
        if not raw or not raw["test"]:
            raise NotATestStore("this is not a test order")
        line = next(n for n in raw["lineItems"]["nodes"] if _number(n["id"]) == line_number)
        money = self._money(gid, line) if line["refundableQuantity"] else None
        if not money or _paise(money["amountSet"]["shopMoney"]["amount"]) != amount_paise:
            raise IntegrationError("the store's refundable amount is not the order amount")
        reply = self._ask(
            REFUND,
            key=str(uuid.uuid5(uuid.NAMESPACE_URL, idempotency_key)),
            input={
                "orderId": gid,
                "note": f"ADRIAN {order.order_id}",
                "notify": False,
                "refundLineItems": money["lines"],
                "transactions": [
                    {
                        "orderId": gid,
                        "kind": "REFUND",
                        "gateway": t["gateway"],
                        "parentId": t["parentTransaction"]["id"],
                        "amount": t["amountSet"]["shopMoney"]["amount"],
                    }
                    for t in money["suggestedTransactions"]
                ],
            },
        )["refundCreate"]
        if reply["userErrors"] or not reply["refund"]:
            raise IntegrationError("Shopify did not accept the refund")
        return reply["refund"]["id"]

    def replace(self, order: Order, idempotency_key: str) -> str:
        raise IntegrationError("replacements are made by a person in Shopify")


def signed_by_shopify(body: bytes, signature: str, secret: str) -> bool:
    """True when the webhook came from Shopify. Without a secret nothing is trusted."""
    if not secret:
        raise ValueError("SHOPIFY_CLIENT_SECRET is not set")
    made = base64.b64encode(hmac.new(secret.encode(), body, hashlib.sha256).digest())
    return hmac.compare_digest(made, signature.encode())


def refunded_lines(payload: dict) -> list[tuple[str, str, int]]:
    """(ADRIAN order number, refund reference, paise) for each line of a refunds/create message."""
    found = []
    for item in payload.get("refund_line_items", []):
        order_id = f"SH-{int(payload['order_id'])}-{int(item['line_item_id'])}"
        paid = _paise(str(item["subtotal"])) + _paise(str(item.get("total_tax") or 0))
        found.append((order_id, f"gid://shopify/Refund/{int(payload['id'])}", paid))
    return found
