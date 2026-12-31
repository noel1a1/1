"""The stop switch, autonomy levels and people's decisions, for one company."""

import sqlalchemy as sa

from adrian.domain.models import ClaimType, Level
from adrian.settings import Company
from adrian.storage.store import Store, now
from adrian.storage.tables import autonomy, controls, reviews

SYSTEM = "system"  # the audit log keeps company-wide changes under this case name


class Control:
    def __init__(self, store: Store, company: Company):
        self._store, self._company = store, company
        self._engine, self._tenant = store.engine, store.tenant_id

    def _put(self, table: sa.Table, where: dict, values: dict) -> None:
        same = sa.and_(*(table.c[k] == v for k, v in where.items()))
        with self._engine.begin() as db:
            if not db.execute(sa.update(table).where(same).values(**values)).rowcount:
                db.execute(sa.insert(table).values(**where, **values))

    # Stop switch
    def stopped(self) -> bool:
        query = sa.select(controls.c.stopped).where(controls.c.tenant_id == self._tenant)
        with self._engine.connect() as db:
            return bool(db.execute(query).scalar()) or not self._company.automatic_actions

    def set_stopped(self, stopped: bool, by: str) -> None:
        self._store.write_audit(SYSTEM, "stop_switch", {"stopped": stopped, "by": by})
        self._put(controls, {"tenant_id": self._tenant}, {"stopped": stopped})

    # Levels
    def _row(self, claim_type: ClaimType) -> dict:
        query = sa.select(autonomy).where(
            autonomy.c.tenant_id == self._tenant, autonomy.c.claim_type == claim_type.value
        )
        with self._engine.connect() as db:
            row = db.execute(query).mappings().first()
        start = self._company.autonomy.start.get(claim_type, Level.SHADOW)
        return (
            dict(row) if row else {"level": start, "changed_at": "", "changed_by": "company file"}
        )

    def level(self, claim_type: ClaimType) -> Level:
        return Level(self._row(claim_type)["level"])

    def changed(self, claim_type: ClaimType) -> tuple[str, str]:
        """When and by whom the level was last changed."""
        row = self._row(claim_type)
        return row["changed_at"], row["changed_by"]

    def set_level(self, claim_type: ClaimType, level: Level, by: str, why: str) -> None:
        old = self.level(claim_type)
        self._store.write_audit(
            SYSTEM,
            "autonomy",
            {"claim_type": claim_type.value, "from": old, "to": level, "by": by, "why": why},
        )
        self._put(
            autonomy,
            {"tenant_id": self._tenant, "claim_type": claim_type.value},
            {"level": int(level), "changed_at": now(), "changed_by": by},
        )

    # People's decisions
    def add_review(self, **row) -> None:
        key = {"tenant_id": self._tenant, "case_id": row.pop("case_id"), "kind": row.pop("kind")}
        self._put(reviews, key, row | {"at": now()})

    def reviews(self, claim_type: ClaimType | None = None, since: str = "") -> list[dict]:
        """Newest first."""
        query = sa.select(reviews).where(reviews.c.tenant_id == self._tenant, reviews.c.at > since)
        if claim_type:
            query = query.where(reviews.c.claim_type == claim_type.value)
        with self._engine.connect() as db:
            rows = db.execute(query.order_by(reviews.c.at.desc())).mappings().all()
        return [dict(r) for r in rows]

    def record(self, claim_type: ClaimType) -> tuple[int, int]:
        """(reviewed, wrong) for the newest proposals judged since the level last changed."""
        since, _ = self.changed(claim_type)
        judged = [r for r in self.reviews(claim_type, since) if r["agreed"] is not None]
        recent = judged[: self._company.autonomy.window]
        return len(recent), sum(not r["agreed"] for r in recent)
