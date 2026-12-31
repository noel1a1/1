"""The web service. It checks who is asking, then calls the services. No decisions live here.

The company and the customer always come from the session, never from the request (rule 8).
"""

import base64
import hashlib
import json
import logging
import os
import re
import time
from pathlib import Path
from typing import Annotated, Literal

import sqlalchemy as sa
from fastapi import Depends, FastAPI, File, Form, HTTPException, Request, Response, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel, Field

from adrian.agent.graph import OrderNotFound
from adrian.domain.models import Action, ClaimType
from adrian.integrations.shopify import refunded_lines, signed_by_shopify
from adrian.models.learned_type import Versions
from adrian.rules.autonomy import why_not_up, wrong_range
from adrian.service import intake, privacy, review
from adrian.service.monitor import health as health_of
from adrian.service.office import Office
from adrian.service.simulate import Changes, simulate
from adrian.settings import ROOT
from adrian.storage.accounts import SESSION_SECONDS, Accounts, User

log = logging.getLogger("adrian.api")
COOKIE = "adrian_session"
HOOKS = "/webhooks/"  # signed by the store instead
MAX_BODY = 40 * 1024 * 1024
SCREENS = ROOT / "web" / "out"

NOTICE = (
    "ADRIAN is an AI system. It uses your order details, messages, recordings and photos only to "
    "handle your claim. Recordings and bills are deleted once read. Location details are removed "
    "from photos. Messages and photos are erased {days} days after a claim closes, or sooner if "
    "you ask. A record of each decision, without your words, is kept. You can ask for a person at "
    "any time."
)


class SignIn(BaseModel):
    company: str = Field(max_length=50)
    name: str = Field(max_length=50)
    password: str = Field(max_length=200)


class Decision(BaseModel):
    action: Action
    reason: str = Field(default="", max_length=50)
    claim_type: ClaimType | None = None  # what the reviewer says the problem really was


class Words(BaseModel):
    text: str = Field(max_length=2000)


class Check(BaseModel):
    right: bool


class Settle(BaseModel):
    went_through: bool


class Stop(BaseModel):
    stopped: bool


class UseVersion(BaseModel):
    version: int | None


class Move(BaseModel):
    claim_type: ClaimType
    direction: Literal["up", "down"]


def _security_headers(folder: Path) -> dict[str, str]:
    """Only scripts that are part of our own built pages may run."""
    hashes = set()
    for page in folder.rglob("*.html"):
        for script in re.findall(
            r"<script(?![^>]*\ssrc=)[^>]*>(.*?)</script>", page.read_text("utf-8"), re.S
        ):
            digest = base64.b64encode(hashlib.sha256(script.encode()).digest()).decode()
            hashes.add(f"'sha256-{digest}'")
    scripts = " ".join(["'self'", *sorted(hashes)])
    return {
        "Content-Security-Policy": (
            f"default-src 'self'; script-src {scripts}; style-src 'self' 'unsafe-inline'; "
            "img-src 'self' blob: data:; media-src 'self' blob:; frame-ancestors 'none'; "
            "base-uri 'none'; form-action 'self'"
        ),
        "X-Content-Type-Options": "nosniff",
        "X-Frame-Options": "DENY",
        "Referrer-Policy": "no-referrer",
        "Permissions-Policy": "camera=(self), microphone=(self), geolocation=()",
    }


def create_api(
    offices: dict[str, Office],
    accounts: Accounts,
    screens: Path = SCREENS,
    demo_accounts: list[dict] | None = None,
) -> FastAPI:
    api = FastAPI(title="ADRIAN", docs_url=None, redoc_url=None, openapi_url=None)
    headers = _security_headers(screens)
    engine: sa.Engine = next(iter(offices.values())).store.engine

    @api.middleware("http")
    async def guard(request: Request, call_next):
        started = time.perf_counter()
        response = None
        if request.method not in ("GET", "HEAD"):
            chunked = "transfer-encoding" in request.headers  # its size is not known in advance
            size = request.headers.get("content-length", "" if chunked else "0")
            if not size.isdigit() or int(size) > MAX_BODY:
                response = JSONResponse({"detail": "That is too large to send."}, 413)
            elif request.headers.get("x-adrian") != "1" and not request.url.path.startswith(HOOKS):
                # Other websites cannot add this header, so they cannot act for a signed-in user.
                response = JSONResponse({"detail": "Please use the ADRIAN screens."}, 403)
        response = response or await call_next(request)
        response.headers.update(headers)
        if request.url.path.startswith("/api/"):
            response.headers["Cache-Control"] = "no-store"
            took = (time.perf_counter() - started) * 1000
            log.info(
                "%s %s %d %.0fms", request.method, request.url.path, response.status_code, took
            )
        return response

    @api.exception_handler(OrderNotFound)
    @api.exception_handler(intake.BadUpload)
    @api.exception_handler(review.NotAllowed)
    @api.exception_handler(privacy.OpenClaims)
    def explain(_: Request, error: Exception):
        return JSONResponse(
            {"detail": str(error)}, 404 if isinstance(error, OrderNotFound) else 409
        )

    def person(request: Request) -> User:
        user = accounts.who(request.cookies.get(COOKIE))
        if user is None or user.tenant_id not in offices:
            raise HTTPException(401, "Please sign in.")
        return user

    Signed = Annotated[User, Depends(person)]

    def only(*roles: str):
        def check(user: Signed) -> User:
            if user.role not in roles:
                raise HTTPException(403, "Your account cannot do this.")
            return user

        return Depends(check)

    Customer = Annotated[User, only("customer")]
    Staff = Annotated[User, only("reviewer", "manager")]
    Manager = Annotated[User, only("manager")]

    def office(user: User) -> Office:
        return offices[user.tenant_id]

    # Health
    @api.get("/health")
    def health():
        return {"ok": True}

    @api.get("/ready")
    def ready():
        with engine.connect() as db:
            db.execute(sa.text("SELECT 1"))
        return {"ok": True, "jobs": next(iter(offices.values())).jobs.counts()}

    # Sign-in
    @api.get("/api/start")
    def start():
        names = [{"id": k, "name": o.company.company_name} for k, o in offices.items()]
        return {"companies": names, "demo": demo_accounts or []}

    @api.post("/api/sign-in")
    def sign_in(form: SignIn, request: Request, response: Response):
        source = request.client.host if request.client else "unknown"
        name_ok = accounts.allow(f"sign-in:{form.company}:{form.name}", 10, 900)
        if not (name_ok and accounts.allow(f"sign-in-from:{source}", 100, 900)):
            raise HTTPException(429, "Too many tries. Please wait 15 minutes.")
        token = accounts.sign_in(form.company, form.name, form.password)
        if token is None:
            raise HTTPException(401, "That name or password is not right.")
        response.set_cookie(
            COOKIE,
            token,
            max_age=SESSION_SECONDS,
            httponly=True,
            samesite="strict",
            secure=request.url.scheme == "https" or os.environ.get("ADRIAN_HTTPS") == "1",
        )
        return {"ok": True}

    @api.post("/api/sign-out")
    def sign_out(request: Request, response: Response):
        accounts.sign_out(request.cookies.get(COOKIE, ""))
        response.delete_cookie(COOKIE)
        return {"ok": True}

    @api.get("/api/me")
    def me(user: Signed):
        company = office(user).company
        accepted = (user.notice_accepted or "").split(" ")[0] == company.privacy.notice_version
        return {
            "name": user.name,
            "role": user.role,
            "company": company.company_name,
            "notice": None if accepted else NOTICE.format(days=company.privacy.keep_days),
        }

    # Customers
    @api.post("/api/notice")
    def notice(user: Customer):
        accounts.accept_notice(user, office(user).company.privacy.notice_version)
        return {"ok": True}

    @api.get("/api/orders")
    def orders(user: Customer):
        return [
            o.model_dump(
                mode="json", include={"order_id", "product", "amount_paise", "delivered_on"}
            )
            for o in office(user).shop.orders_for(user.customer_id)
        ]

    @api.get("/api/cases")
    def cases(user: Customer):
        return [
            {k: c[k] for k in ("case_id", "order_id", "status", "created_at")}
            for c in office(user).store.cases_of(user.customer_id)
        ]

    @api.get("/api/cases/{case_id}")
    def case(case_id: str, user: Customer):
        o = office(user)
        found = o.store.get_case(case_id, user.customer_id)
        if found is None:
            raise HTTPException(404, "There is no such case on your account.")
        return {
            "case_id": case_id,
            "order_id": found["order_id"],
            "status": found["status"],
            "busy": case_id in o.jobs.busy_cases(user.tenant_id),
            "messages": [
                {k: m[k] for k in ("message_id", "sender", "text", "attached", "at")}
                for m in o.store.messages_of(case_id)
            ],
        }

    @api.post("/api/claims", status_code=202)
    def claim(
        user: Customer,
        order_id: Annotated[str, Form(max_length=50)],
        text: Annotated[str, Form(max_length=4000)] = "",
        case_id: Annotated[str | None, Form(max_length=50)] = None,
        photo: Annotated[UploadFile | None, File()] = None,
        audio: Annotated[UploadFile | None, File()] = None,
        bill: Annotated[UploadFile | None, File()] = None,
    ):
        o = office(user)
        version = o.company.privacy.notice_version
        if (user.notice_accepted or "").split(" ")[0] != version:
            raise HTTPException(409, "Please read and accept the notice first.")
        if not accounts.allow(f"claims:{user.tenant_id}:{user.customer_id}", 30, 3600):
            raise HTTPException(429, "That is a lot of messages. Please wait a while.")
        sent = {"photo": photo, "audio": audio, "bill": bill}
        files = {k: f.file.read(intake.MAX_AUDIO + 1) for k, f in sent.items() if f}
        return {"case_id": intake.receive(o, user.customer_id, order_id, text, files, case_id)}

    @api.get("/api/my-data")
    def my_data(user: Customer):
        return privacy.export(office(user).store, user.customer_id)

    @api.delete("/api/my-data")
    def erase(user: Customer):
        return {"erased": privacy.erase(office(user).store, user.customer_id)}

    # Reviewers
    @api.get("/api/review/queue")
    def queue(user: Staff):
        return {"waiting": review.queue(office(user)), "checks": review.spot_checks(office(user))}

    @api.get("/api/review/cases/{case_id}")
    def record(case_id: str, user: Staff):
        return review.record(office(user), case_id)

    @api.get("/api/review/cases/{case_id}/photo")
    def photo_of(case_id: str, user: Staff):
        store = office(user).store
        found = store.case(case_id)
        data = found and found["photo_hash"]
        data = data and store.get_photo(found["photo_hash"], found["order_id"])
        if not data:
            raise HTTPException(404, "There is no photo.")
        return Response(bytes(data), media_type="image/jpeg")

    @api.post("/api/review/cases/{case_id}/decide")
    def decide(case_id: str, form: Decision, user: Staff):
        told = review.decide(office(user), user, case_id, form.action, form.reason, form.claim_type)
        return {"told": told}

    @api.post("/api/review/cases/{case_id}/message")
    def message(case_id: str, form: Words, user: Staff):
        review.write(office(user), user, case_id, form.text)
        return {"ok": True}

    @api.post("/api/review/cases/{case_id}/check")
    def check(case_id: str, form: Check, user: Staff):
        review.spot_check(office(user), user, case_id, form.right)
        return {"ok": True}

    # Managers
    @api.post("/api/review/cases/{case_id}/settle")
    def settle(case_id: str, form: Settle, user: Manager):
        review.settle(office(user), user, case_id, form.went_through)
        return {"ok": True}

    @api.get("/api/manager")
    def overview(user: Manager):
        o = office(user)
        rules, levels = o.company.autonomy, []
        for kind in ClaimType:
            if kind is ClaimType.OTHER:
                continue
            level, (seen, wrong) = o.control.level(kind), o.control.record(kind)
            at, by = o.control.changed(kind)
            levels.append(
                {
                    "claim_type": kind.value,
                    "level": int(level),
                    "reviewed": seen,
                    "wrong": wrong,
                    "wrong_range": wrong_range(seen, wrong),
                    "why_not_up": why_not_up(level, seen, wrong, rules),
                    "changed_at": at,
                    "changed_by": by,
                    "can_pay": kind.value in o.company.payouts.claim_types,
                }
            )
        states: dict[str, int] = {}
        for c in o.store.list_cases():
            states[c["status"]] = states.get(c["status"], 0) + 1
        t = o.company.thresholds
        return {
            "stopped": o.control.stopped(),
            "health": health_of(o),
            "levels": levels,
            "learned": Versions(o.store).all(),
            "cases": states,
            "rules": {
                "auto_limit_rupees": o.company.payouts.auto_limit_rupees,
                "damaged_days": o.company.windows.damaged_days,
                "damage_score": t.damage_score,
                "item_match_score": t.item_match_score,
                "risk_score": t.risk_score,
                "max_questions": o.company.conversation.max_questions,
            },
        }

    @api.put("/api/manager/stop")
    def stop(form: Stop, user: Manager):
        office(user).control.set_stopped(form.stopped, user.name)
        return {"stopped": office(user).control.stopped()}

    @api.put("/api/manager/level")
    def level(form: Move, user: Manager):
        up = form.direction == "up"
        return {"level": int(review.move_level(office(user), user, form.claim_type, up))}

    @api.put("/api/manager/learned")
    def use_version(form: UseVersion, user: Manager):
        try:
            Versions(office(user).store).use(form.version, user.name)
        except ValueError as error:
            raise HTTPException(409, str(error)) from error
        return {"ok": True}

    @api.post("/api/manager/simulate")
    def try_rules(form: Changes, user: Manager):
        return simulate(office(user), form)

    # Store platforms
    @api.post(HOOKS + "shopify/{tenant_id}")
    async def from_shopify(tenant_id: str, request: Request):
        """Shopify may send the same message several times, and expects an answer in 5 seconds."""
        o = offices.get(tenant_id)
        if o is None or o.company.shop.kind != "shopify":
            raise HTTPException(404, "There is nothing here.")
        body = await request.body()
        signature = request.headers.get("x-shopify-hmac-sha256", "")
        if not signed_by_shopify(body, signature, os.environ.get("SHOPIFY_CLIENT_SECRET", "")):
            raise HTTPException(401, "The signature is not right.")
        if request.headers.get("x-shopify-shop-domain") != o.company.shop.domain:
            raise HTTPException(401, "This is another shop.")
        if request.headers.get("x-shopify-topic") == "refunds/create":
            await run_in_threadpool(store_refund, o, request.headers["x-shopify-webhook-id"], body)
        return {"ok": True}

    def store_refund(o: Office, webhook_id: str, body: bytes) -> None:
        for order_id, reference, paise in refunded_lines(json.loads(body)):
            # Safe to repeat, so the message is marked as handled only after the work is done.
            case_id = o.store.refunded_by_store(order_id, reference, paise)
            if o.store.first_time(f"{webhook_id}:{order_id}"):
                detail = {"order_id": order_id, "reference": reference}
                o.store.write_audit(case_id, "store_confirmed_refund", detail)

    # Screens
    @api.get("/{path:path}", include_in_schema=False)
    def screen(path: str):
        if path.startswith("api/"):
            raise HTTPException(404, "There is nothing here.")
        root = screens.resolve()
        for name in (path, f"{path}.html", f"{path}/index.html".lstrip("/")):
            file = (root / name).resolve()
            if file.is_file() and file.is_relative_to(root):
                return FileResponse(file)
        raise HTTPException(404, "There is nothing here.")

    return api
