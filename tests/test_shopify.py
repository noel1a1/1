"""The Shopify adapter against a pretend Shopify. No real store has been called."""

import base64
import hashlib
import hmac
import json

import httpx
import pytest
from starlette.testclient import TestClient

from adrian.domain.models import Action, Category, Ruling
from adrian.integrations.base import IntegrationError
from adrian.integrations.calls import Caller, Fuse, Unavailable
from adrian.integrations.shopify import NotATestStore, ShopifyStore, signed_by_shopify
from adrian.service.api import create_api
from adrian.service.office import Office
from adrian.storage.accounts import Accounts
from adrian.storage.control import Control

DOMAIN = "adrian-test.myshopify.com"
SECRET = "test-only-secret"


class PretendShopify:
    """Answers like the Admin API, and keeps every refund it makes."""

    def __init__(self):
        self.development, self.test_order, self.currency = True, True, "INR"
        self.price, self.refundable = "499.00", 1
        self.tokens, self.refunds, self.asked = 0, {}, []
        self.trouble: list = []  # answers or errors to give before behaving
        self.lose_reply = False

    def __call__(self, request):
        if request.url.path.endswith("access_token"):
            self.tokens += 1
            return httpx.Response(
                200, json={"access_token": f"t{self.tokens}", "expires_in": 86399}
            )
        body = json.loads(request.content)
        query, variables = body["query"], body["variables"]
        self.asked.append(query.split("(")[0].split(" ")[1])
        if self.trouble:
            problem = self.trouble.pop(0)
            if isinstance(problem, Exception):
                raise problem
            return problem
        if request.headers["x-shopify-access-token"] != f"t{self.tokens}":
            return httpx.Response(401)
        return httpx.Response(200, json={"data": self.answer(query, variables)})

    def order(self):
        line = {
            "id": "gid://shopify/LineItem/22",
            "title": "Ceramic coffee mug",
            "refundableQuantity": self.refundable,
            "product": {"productType": "Kitchen"},
        }
        return {
            "id": "gid://shopify/Order/1001",
            "test": self.test_order,
            "customer": {"id": "gid://shopify/Customer/7"},
            "fulfillments": [{"deliveredAt": "2026-12-30T10:00:00Z"}],
            "lineItems": {"nodes": [line]},
        }

    def answer(self, query, variables):
        if query.startswith("query Store"):
            return {"shop": {"plan": {"partnerDevelopment": self.development}}}
        if query.startswith("query Orders"):
            return {"orders": {"nodes": [self.order()]}}
        if query.startswith("query Order"):
            return {"order": self.order() if variables["id"].endswith("/1001") else None}
        if query.startswith("query Money"):
            money = {"shopMoney": {"amount": self.price, "currencyCode": self.currency}}
            paid = {"gateway": "bogus", "parentTransaction": {"id": "gid://t/1"}}
            return {
                "order": {
                    "suggestedRefund": {
                        "amountSet": money,
                        "suggestedTransactions": [paid | {"amountSet": money}],
                    }
                }
            }
        assert "@idempotent" in query  # required since 2026-07
        key = variables["key"]
        self.refunds.setdefault(key, variables["input"])
        if self.lose_reply:
            self.lose_reply = False
            raise httpx.ReadTimeout("the refund was made, but the answer was lost")
        return {"refundCreate": {"refund": {"id": "gid://shopify/Refund/5"}, "userErrors": []}}


@pytest.fixture
def shopify():
    return PretendShopify()


def connect(shopify, **kwargs):
    client = httpx.Client(transport=httpx.MockTransport(shopify))
    caller = Caller(client, sleep=lambda _: None, **kwargs)
    return ShopifyStore("demokart", DOMAIN, "id", SECRET, client=client, caller=caller)


# Reading orders
def test_an_order_line_becomes_an_order(shopify):
    order = connect(shopify).get_order("7", "SH-1001-22")
    assert (order.amount_paise, order.product) == (49900, "Ceramic coffee mug")
    assert str(order.delivered_on) == "2026-12-30" and order.tenant_id == "demokart"
    assert order.category in set(Category) and not order.in_stock
    assert connect(shopify).orders_for("7") == [order]


@pytest.mark.parametrize(
    ("customer", "order"),
    [("8", "SH-1001-22"), ("7", "SH-9-22"), ("7", "SH-1001-23"), ("7", 'SH-1") {x}-2'), ("7", "")],
)
def test_other_peoples_and_strange_order_numbers_are_not_found(shopify, customer, order):
    assert connect(shopify).get_order(customer, order) is None


def test_a_customer_id_cannot_widen_the_search(shopify):
    assert connect(shopify).orders_for("7 OR customer_id:8") == []


def test_other_currencies_are_left_out(shopify):
    shopify.currency = "USD"
    assert connect(shopify).get_order("7", "SH-1001-22") is None


# Rule 15: no real money
def test_a_real_store_is_refused(shopify):
    shopify.development = False
    with pytest.raises(NotATestStore):
        connect(shopify)


def test_a_real_order_is_never_refunded(shopify):
    store = connect(shopify)
    order = store.get_order("7", "SH-1001-22")
    shopify.test_order = False
    assert store.get_order("7", "SH-1001-22") is None
    with pytest.raises(NotATestStore):
        store.refund(order, order.amount_paise, "k")
    assert not shopify.refunds


@pytest.mark.parametrize("domain", ["evil.example", "a.myshopify.com.evil.example", "x/y"])
def test_only_shopify_addresses_receive_the_secret(domain):
    with pytest.raises(ValueError):
        ShopifyStore("demokart", domain, "id", SECRET)


# Refunds
def test_a_repeated_refund_uses_the_same_key(shopify):
    store = connect(shopify)
    order = store.get_order("7", "SH-1001-22")
    assert store.refund(order, 49900, "demokart:1") == store.refund(order, 49900, "demokart:1")
    assert len(shopify.refunds) == 1
    sent = next(iter(shopify.refunds.values()))
    assert sent["transactions"][0]["amount"] == "499.00" and sent["notify"] is False


def test_a_lost_answer_does_not_pay_twice(shopify):
    store = connect(shopify)
    order = store.get_order("7", "SH-1001-22")
    shopify.lose_reply = True
    assert store.refund(order, 49900, "k").endswith("/5")
    assert shopify.asked.count("Refund") == 2 and len(shopify.refunds) == 1


@pytest.mark.parametrize(("price", "left"), [("450.00", 1), ("499.00", 0)])
def test_a_changed_order_is_not_refunded(shopify, price, left):
    store = connect(shopify)
    order = store.get_order("7", "SH-1001-22")
    shopify.price, shopify.refundable = price, left
    with pytest.raises(IntegrationError):
        store.refund(order, 49900, "k")
    assert not shopify.refunds


def test_replacements_are_left_to_people(shopify):
    store = connect(shopify)
    with pytest.raises(IntegrationError):
        store.replace(store.get_order("7", "SH-1001-22"), "k")


# Trouble
def test_an_expired_token_is_renewed_once(shopify):
    store = connect(shopify)
    shopify.tokens += 1  # the token ADRIAN holds stops working
    assert store.get_order("7", "SH-1001-22")
    assert shopify.tokens == 3


def test_a_withdrawn_app_does_not_loop(shopify):
    store = connect(shopify)
    shopify.trouble = [httpx.Response(401)] * 10
    with pytest.raises(IntegrationError):
        store.get_order("7", "SH-1001-22")
    assert len(shopify.trouble) == 7


@pytest.mark.parametrize(
    "trouble",
    [
        httpx.Response(503),
        httpx.Response(429, headers={"retry-after": "1"}),
        httpx.ConnectError(""),
    ],
)
def test_short_trouble_is_retried(shopify, trouble):
    store = connect(shopify)
    shopify.trouble = [trouble, trouble]
    assert store.get_order("7", "SH-1001-22")


def test_errors_in_a_good_answer_are_noticed(shopify):
    store = connect(shopify)
    shopify.trouble = [httpx.Response(200, json={"errors": [{"message": "no"}], "data": None})]
    with pytest.raises(IntegrationError):
        store.get_order("7", "SH-1001-22")


def test_waits_grow_and_respect_the_server():
    waits = []
    answers = iter([httpx.Response(500), httpx.Response(429, headers={"retry-after": "9"})])
    client = httpx.Client(
        transport=httpx.MockTransport(lambda _: next(answers, httpx.Response(200)))
    )
    assert Caller(client, sleep=waits.append).post("https://x.test").status_code == 200
    assert 0.25 <= waits[0] <= 0.75 and waits[1] == 9


def test_a_broken_service_is_left_alone_for_a_while():
    now, sent = [0.0], []

    def down(request):
        sent.append(request)
        return httpx.Response(500)

    fuse = Fuse(failures=3, rest=30, clock=lambda: now[0])
    client = httpx.Client(transport=httpx.MockTransport(down))
    caller = Caller(client, attempts=3, fuse=fuse, sleep=lambda _: None)
    with pytest.raises(IntegrationError):
        caller.post("https://x.test")
    with pytest.raises(Unavailable):
        caller.post("https://x.test")
    assert len(sent) == 3
    now[0] = 31
    with pytest.raises(IntegrationError):
        caller.post("https://x.test")
    assert len(sent) == 4  # one try, then it rests again


# Messages from Shopify
def sign(body, secret=SECRET):
    return base64.b64encode(hmac.new(secret.encode(), body, hashlib.sha256).digest()).decode()


REFUND = {
    "id": 5,
    "order_id": 1001,
    "refund_line_items": [{"line_item_id": 22, "subtotal": 450.0, "total_tax": 49.0}],
}


@pytest.fixture
def hook(world, shopify, tmp_path, monkeypatch):
    monkeypatch.setenv("SHOPIFY_CLIENT_SECRET", SECRET)
    shop = world.company.shop.model_copy(update={"kind": "shopify", "domain": DOMAIN})
    company = world.company.model_copy(update={"shop": shop})
    world.shopify = connect(shopify)
    office = Office(company, world.store, world.shopify, Control(world.store, company), world.jobs)
    (tmp_path / "index.html").write_text("", encoding="utf-8")
    offices = {"demokart": office, "nestly": world.office}
    client = TestClient(create_api(offices, Accounts(world.store.engine), tmp_path))

    def send(payload=REFUND, to="demokart", message="m1", **headers):
        body = json.dumps(payload).encode()
        sent = {
            "x-shopify-hmac-sha256": sign(body),
            "x-shopify-shop-domain": DOMAIN,
            "x-shopify-topic": "refunds/create",
            "x-shopify-webhook-id": message,
        } | {k.replace("_", "-"): v for k, v in headers.items()}
        return client.post(f"/webhooks/shopify/{to}", content=body, headers=sent).status_code

    return send


def test_a_refund_made_in_shopify_stops_adrian_paying_again(world, hook):
    assert hook() == 200 and hook() == 200  # Shopify may send the same message twice
    slot = world.store.compensation_for("SH-1001-22")
    assert (slot["status"], slot["amount_paise"]) == ("done", 49900)
    assert world.events("store") == ["store_confirmed_refund"]
    order = world.shopify.get_order("7", "SH-1001-22")
    from adrian.agent.payouts import pay

    ruling = Ruling(action=Action.REFUND, amount_paise=49900)
    assert pay(world.store, world.shopify, order, "CASE-1", ruling)[0] is False


def test_a_message_settles_an_unconfirmed_refund(world, hook):
    world.store.reserve_compensation("SH-1001-22", "CASE-1", "refund", 49900)
    world.store.finish_compensation("SH-1001-22", "unknown", None)
    assert hook() == 200
    slot = world.store.compensation_for("SH-1001-22")
    assert (slot["status"], slot["case_id"]) == ("done", "CASE-1")


def test_false_messages_are_refused(world, hook):
    assert hook(x_shopify_hmac_sha256="") == 401
    assert hook(x_shopify_hmac_sha256=sign(b"other")) == 401
    assert hook(x_shopify_shop_domain="other.myshopify.com") == 401
    assert hook(to="nestly") == 404 and hook(to="nobody") == 404
    assert world.store.compensation_for("SH-1001-22") is None


def test_nothing_is_trusted_without_a_secret():
    with pytest.raises(ValueError):
        signed_by_shopify(b"x", sign(b"x", "k"), "")
