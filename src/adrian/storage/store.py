"""Cases, photos, compensation, messages and the audit log of one company."""

import json
import uuid
from collections.abc import Sequence
from datetime import UTC, datetime

import sqlalchemy as sa
from sqlalchemy.dialects import postgresql, sqlite
from sqlalchemy.exc import IntegrityError

from adrian.storage.tables import (
    audit,
    cases,
    compensation,
    connect,
    lessons,
    messages,
    photo_descriptions,
    photos,
    queue,
    runs,
    webhooks,
)


def now() -> str:
    return datetime.now(UTC).isoformat()


def new_case_id() -> str:
    return f"CASE-{uuid.uuid4().hex[:10].upper()}"


class Store:
    """Every method takes the tenant from the instance, so one company cannot read another's."""

    def __init__(self, database: str | sa.Engine, tenant_id: str):
        self.tenant_id = tenant_id
        self.engine = connect(database) if isinstance(database, str) else database

    def _insert_new(self, table: sa.Table):
        """An insert that does nothing when the row is already there."""
        kind = postgresql if self.engine.dialect.name == "postgresql" else sqlite
        return kind.insert(table).on_conflict_do_nothing()

    # Cases
    def save_case(self, **row) -> None:
        row["tenant_id"] = self.tenant_id
        with self.engine.begin() as db:
            changed = db.execute(
                sa.update(cases)
                .where(cases.c.case_id == row["case_id"], cases.c.tenant_id == self.tenant_id)
                .values(**row)
            )
            if changed.rowcount == 0:
                db.execute(sa.insert(cases).values(**row))

    def get_case(self, case_id: str, customer_id: str) -> dict | None:
        query = sa.select(cases).where(
            cases.c.case_id == case_id,
            cases.c.tenant_id == self.tenant_id,
            cases.c.customer_id == customer_id,
        )
        with self.engine.connect() as db:
            row = db.execute(query).mappings().first()
        return dict(row) if row else None

    def list_cases(self, status: str | None = None) -> Sequence[dict]:
        query = sa.select(cases).where(cases.c.tenant_id == self.tenant_id)
        if status:
            query = query.where(cases.c.status == status)
        with self.engine.connect() as db:
            rows = db.execute(query.order_by(cases.c.created_at.desc())).mappings().all()
        return [dict(r) for r in rows]

    def case(self, case_id: str) -> dict | None:
        """For the company's own staff."""
        query = sa.select(cases).where(
            cases.c.case_id == case_id, cases.c.tenant_id == self.tenant_id
        )
        with self.engine.connect() as db:
            row = db.execute(query).mappings().first()
        return dict(row) if row else None

    def cases_of(self, customer_id: str) -> Sequence[dict]:
        return [c for c in self.list_cases() if c["customer_id"] == customer_id]

    def move_case(self, case_id: str, old: str, new: str) -> bool:
        """Change the status only if it is still `old`, so that two people cannot both decide."""
        closed = now() if new == "closed" else None
        with self.engine.begin() as db:
            changed = db.execute(
                sa.update(cases)
                .where(
                    cases.c.case_id == case_id,
                    cases.c.tenant_id == self.tenant_id,
                    cases.c.status == old,
                )
                .values(status=new, closed_at=closed)
            )
        return changed.rowcount == 1

    # Messages
    def add_message(
        self, case_id: str, sender: str, text: str, attached: str = "", message_id: str = ""
    ) -> None:
        """Adding the same message_id twice keeps the first."""
        with self.engine.begin() as db:
            db.execute(
                self._insert_new(messages).values(
                    message_id=message_id or uuid.uuid4().hex,
                    tenant_id=self.tenant_id,
                    case_id=case_id,
                    sender=sender,
                    text=text,
                    attached=attached,
                    at=now(),
                )
            )

    def set_message_text(self, message_id: str, text: str) -> None:
        """Fills in what was said in a recording."""
        with self.engine.begin() as db:
            db.execute(
                sa.update(messages)
                .where(messages.c.message_id == message_id, messages.c.tenant_id == self.tenant_id)
                .values(text=text)
            )

    def messages_of(self, case_id: str) -> list[dict]:
        query = (
            sa.select(messages)
            .where(messages.c.tenant_id == self.tenant_id, messages.c.case_id == case_id)
            .order_by(messages.c.at)
        )
        with self.engine.connect() as db:
            return [dict(r) for r in db.execute(query).mappings()]

    # Queue for people
    def put_in_queue(self, case_id: str, flags: Sequence[str], negativity: float | None) -> None:
        mine = (queue.c.tenant_id == self.tenant_id, queue.c.case_id == case_id)
        with self.engine.begin() as db:
            db.execute(sa.delete(queue).where(*mine))
            db.execute(
                sa.insert(queue).values(
                    tenant_id=self.tenant_id,
                    case_id=case_id,
                    flags=json.dumps(sorted(flags)),
                    negativity=negativity,
                )
            )

    def waiting_cases(self) -> Sequence[dict]:
        """Every case a person must handle, even one that has no queue row."""
        query = (
            sa.select(cases, queue.c.flags, queue.c.negativity)
            .outerjoin(
                queue,
                sa.and_(queue.c.tenant_id == cases.c.tenant_id, queue.c.case_id == cases.c.case_id),
            )
            .where(cases.c.tenant_id == self.tenant_id, cases.c.status == "with_person")
        )
        with self.engine.connect() as db:
            rows = db.execute(query).mappings().all()
        return [{**r, "flags": json.loads(r["flags"] or "[]")} for r in rows]

    def order_history(self, order_id: str) -> tuple[int, bool]:
        """Questions asked and whether a person has the order, across all of its cases.

        Counting per order stops someone dodging a limit by opening a fresh case.
        """
        query = sa.select(cases.c.questions_asked, cases.c.status).where(
            cases.c.tenant_id == self.tenant_id, cases.c.order_id == order_id
        )
        with self.engine.connect() as db:
            rows = db.execute(query).all()
        return sum(r.questions_asked for r in rows), any(r.status == "with_person" for r in rows)

    def other_claimed_orders(self, customer_id: str, order_id: str) -> int:
        """How many of this customer's other orders have a claim."""
        query = sa.select(sa.func.count(sa.distinct(cases.c.order_id))).where(
            cases.c.tenant_id == self.tenant_id,
            cases.c.customer_id == customer_id,
            cases.c.order_id != order_id,
        )
        with self.engine.connect() as db:
            return db.execute(query).scalar_one()

    # Photos
    def get_photo(self, photo_hash: str, order_id: str) -> bytes | None:
        query = sa.select(photos.c.jpeg).where(
            photos.c.tenant_id == self.tenant_id,
            photos.c.photo_hash == photo_hash,
            photos.c.order_id == order_id,
        )
        with self.engine.connect() as db:
            return db.execute(query).scalar()

    def add_photo(self, photo_hash: str, order_id: str, jpeg: bytes) -> bool:
        """Save the photo. Return True if it was already used for a different order."""
        with self.engine.begin() as db:
            seen = (
                db.execute(
                    sa.select(photos.c.order_id).where(
                        photos.c.tenant_id == self.tenant_id, photos.c.photo_hash == photo_hash
                    )
                )
                .scalars()
                .all()
            )
            if order_id not in seen:
                db.execute(
                    sa.insert(photos).values(
                        tenant_id=self.tenant_id,
                        photo_hash=photo_hash,
                        order_id=order_id,
                        jpeg=jpeg,
                    )
                )
        return any(other != order_id for other in seen)

    def describe_photo(self, photo_hash: str, description: bytes) -> None:
        with self.engine.begin() as db:
            db.execute(
                self._insert_new(photo_descriptions).values(
                    tenant_id=self.tenant_id, photo_hash=photo_hash, description=description
                )
            )

    def photos_of_other_orders(self, order_id: str) -> list[tuple[str, bytes]]:
        """(hash, description) of every photo sent for a different order of this company."""
        same = sa.and_(
            photo_descriptions.c.tenant_id == photos.c.tenant_id,
            photo_descriptions.c.photo_hash == photos.c.photo_hash,
        )
        query = (
            sa.select(photos.c.photo_hash, photo_descriptions.c.description)
            .join(photo_descriptions, same)
            .where(photos.c.tenant_id == self.tenant_id, photos.c.order_id != order_id)
            .distinct()
        )
        with self.engine.connect() as db:
            return [(r.photo_hash, r.description) for r in db.execute(query)]

    def photo_by_hash(self, photo_hash: str) -> bytes:
        """For comparing photos inside ADRIAN only. Never show the result to a customer."""
        query = sa.select(photos.c.jpeg).where(
            photos.c.tenant_id == self.tenant_id, photos.c.photo_hash == photo_hash
        )
        with self.engine.connect() as db:
            return db.execute(query.limit(1)).scalar_one()

    # Compensation
    def reserve_compensation(
        self, order_id: str, case_id: str, action: str, amount_paise: int
    ) -> bool:
        """Claim the single compensation slot for an order. Only one caller can ever get True."""
        try:
            with self.engine.begin() as db:
                db.execute(
                    sa.insert(compensation).values(
                        tenant_id=self.tenant_id,
                        order_id=order_id,
                        case_id=case_id,
                        action=action,
                        amount_paise=amount_paise,
                        status="reserved",
                    )
                )
            return True
        except IntegrityError:
            return False

    def finish_compensation(self, order_id: str, status: str, reference: str | None) -> None:
        with self.engine.begin() as db:
            db.execute(
                sa.update(compensation)
                .where(
                    compensation.c.tenant_id == self.tenant_id,
                    compensation.c.order_id == order_id,
                    compensation.c.status != "done",  # once confirmed, it stays confirmed
                )
                .values(status=status, reference=reference)
            )

    def compensation_for(self, order_id: str) -> dict | None:
        query = sa.select(compensation).where(
            compensation.c.tenant_id == self.tenant_id, compensation.c.order_id == order_id
        )
        with self.engine.connect() as db:
            row = db.execute(query).mappings().first()
        return dict(row) if row else None

    def refunded_by_store(self, order_id: str, reference: str, amount_paise: int) -> str:
        """The store says this order was refunded. Fill its slot so that ADRIAN never pays again."""
        if self.reserve_compensation(order_id, "store", "refund", amount_paise):
            self.finish_compensation(order_id, "done", reference)
            return "store"
        slot = self.compensation_for(order_id)
        if slot["status"] != "done":
            self.finish_compensation(order_id, "done", reference)
        return slot["case_id"]

    def first_time(self, webhook_id: str) -> bool:
        """False when this message was already handled."""
        with self.engine.begin() as db:
            added = db.execute(
                self._insert_new(webhooks)
                .values(tenant_id=self.tenant_id, webhook_id=webhook_id, at=now())
                .returning(webhooks.c.webhook_id)  # PostgreSQL gives no row count here
            ).first()
        return added is not None

    def release_compensation(self, order_id: str) -> None:
        """A manager confirmed that the store never paid, so the order may be decided again."""
        with self.engine.begin() as db:
            db.execute(
                sa.delete(compensation).where(
                    compensation.c.tenant_id == self.tenant_id,
                    compensation.c.order_id == order_id,
                    compensation.c.status != "done",
                )
            )

    # Monitoring
    def add_run(self, **row) -> None:
        with self.engine.begin() as db:
            db.execute(self._insert_new(runs).values(tenant_id=self.tenant_id, **row))

    def runs_since(self, at: float) -> list[dict]:
        query = sa.select(runs).where(runs.c.tenant_id == self.tenant_id, runs.c.at >= at)
        with self.engine.connect() as db:
            return [dict(r) for r in db.execute(query).mappings()]

    # Privacy
    def erase_case(self, case_id: str) -> None:
        """Remove what the customer wrote and sent. The audit log holds no customer words.

        A photo's fingerprint stays, so the same file still cannot be used for a second claim.
        """
        found = self.case(case_id)
        if not found:
            return
        mine = sa.and_(cases.c.tenant_id == self.tenant_id, cases.c.case_id == case_id)
        with self.engine.begin() as db:
            db.execute(sa.update(cases).where(mine).values(complaint="", last_reply="", note=""))
            db.execute(
                sa.delete(lessons).where(
                    lessons.c.tenant_id == self.tenant_id, lessons.c.case_id == case_id
                )
            )
            db.execute(
                sa.delete(messages).where(
                    messages.c.tenant_id == self.tenant_id, messages.c.case_id == case_id
                )
            )
            sent = sa.select(photos.c.photo_hash).where(
                photos.c.tenant_id == self.tenant_id, photos.c.order_id == found["order_id"]
            )
            db.execute(
                sa.delete(photo_descriptions).where(
                    photo_descriptions.c.tenant_id == self.tenant_id,
                    photo_descriptions.c.photo_hash.in_(sent),
                )
            )
            db.execute(
                sa.update(photos)
                .where(photos.c.tenant_id == self.tenant_id)
                .where(photos.c.order_id == found["order_id"])
                .values(jpeg=b"")
            )

    # Audit
    def asked(self, case_id: str) -> set[str]:
        """The questions this case has already put to the customer, from the audit log."""
        rulings = [
            row["detail"]["ruling"]
            for row in self.read_audit(case_id)
            if row["event"] == "decision"
        ]
        return {r["question"] for r in rulings if r["action"] == "ask" and r["question"]}

    def write_audit(self, case_id: str, event: str, detail: dict) -> None:
        with self.engine.begin() as db:
            db.execute(
                sa.insert(audit).values(
                    tenant_id=self.tenant_id,
                    case_id=case_id,
                    at=now(),
                    event=event,
                    detail=json.dumps(detail, ensure_ascii=False, default=str),
                )
            )

    def read_audit(self, case_id: str) -> list[dict]:
        query = (
            sa.select(audit)
            .where(audit.c.tenant_id == self.tenant_id, audit.c.case_id == case_id)
            .order_by(audit.c.seq)
        )
        with self.engine.connect() as db:
            rows = db.execute(query).mappings().all()
        return [{**r, "detail": json.loads(r["detail"])} for r in rows]
