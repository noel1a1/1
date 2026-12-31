"""Cases, photos, compensation and the audit log, in SQLite for now.

Two promises are enforced by the database itself, not by careful calling code:
- one compensation row per order (a unique key), so racing requests cannot both win;
- audit rows cannot be changed or deleted (triggers).
"""

import json
import uuid
from collections.abc import Sequence
from datetime import UTC, datetime

import sqlalchemy as sa
from sqlalchemy.exc import IntegrityError

meta = sa.MetaData()

cases = sa.Table(
    "cases",
    meta,
    sa.Column("case_id", sa.String, primary_key=True),
    sa.Column("tenant_id", sa.String, nullable=False),
    sa.Column("customer_id", sa.String, nullable=False),
    sa.Column("order_id", sa.String, nullable=False),
    sa.Column("complaint", sa.Text, nullable=False),
    sa.Column("photo_hash", sa.String),
    sa.Column("questions_asked", sa.Integer, nullable=False),
    sa.Column("status", sa.String, nullable=False),
    sa.Column("last_reply", sa.Text, nullable=False),
    sa.Column("created_at", sa.String, nullable=False),
)
photos = sa.Table(
    "photos",
    meta,
    sa.Column("tenant_id", sa.String, primary_key=True),
    sa.Column("photo_hash", sa.String, primary_key=True),
    sa.Column("order_id", sa.String, primary_key=True),
    sa.Column("jpeg", sa.LargeBinary, nullable=False),
)
photo_descriptions = sa.Table(
    "photo_descriptions",
    meta,
    sa.Column("tenant_id", sa.String, primary_key=True),
    sa.Column("photo_hash", sa.String, primary_key=True),
    sa.Column("description", sa.LargeBinary, nullable=False),
)
compensation = sa.Table(
    "compensation",
    meta,
    sa.Column("tenant_id", sa.String, primary_key=True),
    sa.Column("order_id", sa.String, primary_key=True),
    sa.Column("case_id", sa.String, nullable=False),
    sa.Column("action", sa.String, nullable=False),
    sa.Column("amount_paise", sa.Integer, nullable=False),
    sa.Column("status", sa.String, nullable=False),  # reserved, done or unknown
    sa.Column("reference", sa.String),
)
# Kept apart from cases, so nothing that decides a claim reads it by accident.
queue = sa.Table(
    "queue",
    meta,
    sa.Column("tenant_id", sa.String, primary_key=True),
    sa.Column("case_id", sa.String, primary_key=True),
    sa.Column("flags", sa.String, nullable=False),
    sa.Column("negativity", sa.Float),  # empty when the sentiment model failed
)
audit = sa.Table(
    "audit",
    meta,
    sa.Column("seq", sa.Integer, primary_key=True, autoincrement=True),
    sa.Column("tenant_id", sa.String, nullable=False),
    sa.Column("case_id", sa.String, nullable=False),
    sa.Column("at", sa.String, nullable=False),
    sa.Column("event", sa.String, nullable=False),
    sa.Column("detail", sa.Text, nullable=False),
)

_TRIGGERS = [
    f"CREATE TRIGGER IF NOT EXISTS audit_no_{verb.lower()} BEFORE {verb} ON audit "
    "BEGIN SELECT RAISE(ABORT, 'audit log is append-only'); END"
    for verb in ("UPDATE", "DELETE")
]


def new_case_id() -> str:
    return f"CASE-{uuid.uuid4().hex[:10].upper()}"


class Store:
    """Every method takes the tenant from the instance, so one company cannot read another's."""

    def __init__(self, url: str, tenant_id: str):
        self.tenant_id = tenant_id
        self.engine = sa.create_engine(url, connect_args={"timeout": 15})
        with self.engine.begin() as db:
            meta.create_all(db)
            for trigger in _TRIGGERS:
                db.execute(sa.text(trigger))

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
                sa.insert(photo_descriptions)
                .prefix_with("OR IGNORE", dialect="sqlite")
                .values(tenant_id=self.tenant_id, photo_hash=photo_hash, description=description)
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
                    at=datetime.now(UTC).isoformat(),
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
