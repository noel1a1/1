"""The job queue: a table that any number of workers may take work from.

A worker holds a job for a short lease and keeps renewing it. If the worker dies, the lease runs
out and another worker takes the job. Payment stays safe through the one-row-per-order rule.
"""

import random
import time
import uuid
from dataclasses import dataclass

import sqlalchemy as sa
from sqlalchemy.exc import IntegrityError

from adrian.storage.tables import job_files, jobs

LEASE = 60.0  # seconds
MAX_ATTEMPTS = 4


@dataclass(frozen=True)
class Job:
    job_id: str
    tenant_id: str
    customer_id: str
    order_id: str
    case_id: str
    text: str
    attempts: int
    worker: str
    created: float
    files: dict[str, bytes]


class Jobs:
    def __init__(self, engine: sa.Engine, clock=time.time):
        self._engine, self._clock = engine, clock

    def add(
        self,
        tenant_id: str,
        customer_id: str,
        order_id: str,
        case_id: str,
        text: str,
        files: dict[str, bytes],
        job_id: str = "",
    ) -> str:
        job_id, at = job_id or uuid.uuid4().hex, self._clock()
        with self._engine.begin() as db:
            db.execute(
                sa.insert(jobs).values(
                    job_id=job_id,
                    tenant_id=tenant_id,
                    customer_id=customer_id,
                    order_id=order_id,
                    case_id=case_id,
                    text=text,
                    state="queued",
                    not_before=at,
                    created=at,
                )
            )
            for kind, data in files.items():
                db.execute(sa.insert(job_files).values(job_id=job_id, kind=kind, data=data))
        return job_id

    def take(self, worker: str) -> Job | None:
        """The oldest job that is due, or None. Two workers never get the same one."""
        at, other = self._clock(), jobs.alias()
        due = sa.or_(
            sa.and_(jobs.c.state == "queued", jobs.c.not_before <= at),
            sa.and_(jobs.c.state == "running", jobs.c.lease_until < at),
        )
        busy = sa.exists().where(
            other.c.tenant_id == jobs.c.tenant_id,
            other.c.order_id == jobs.c.order_id,
            other.c.state == "running",
            other.c.job_id != jobs.c.job_id,
        )
        chosen = (
            sa.select(jobs.c.job_id)
            .where(due, ~busy)
            .order_by(jobs.c.created)
            .limit(1)
            .with_for_update(skip_locked=True)  # SQLite has one writer and leaves this out
            .scalar_subquery()
        )
        try:
            with self._engine.begin() as db:
                row = (
                    db.execute(
                        sa.update(jobs)
                        .where(jobs.c.job_id == chosen, due)
                        .values(
                            state="running",
                            worker=worker,
                            attempts=jobs.c.attempts + 1,
                            lease_until=at + LEASE,
                        )
                        .returning(jobs)
                    )
                    .mappings()
                    .first()
                )
                if row is None:
                    return None
                files = db.execute(sa.select(job_files).where(job_files.c.job_id == row["job_id"]))
                found = {f.kind: bytes(f.data) for f in files}
        except IntegrityError:
            return None  # another worker started on this order a moment ago
        names = Job.__dataclass_fields__.keys() - {"files"}
        return Job(**{n: row[n] for n in names}, files=found)

    def _mine(self, job: Job):
        """False once the lease was lost and another worker has the job."""
        return sa.and_(
            jobs.c.job_id == job.job_id,
            jobs.c.state == "running",
            jobs.c.worker == job.worker,
            jobs.c.attempts == job.attempts,
        )

    def renew(self, job: Job) -> bool:
        with self._engine.begin() as db:
            changed = db.execute(
                sa.update(jobs).where(self._mine(job)).values(lease_until=self._clock() + LEASE)
            )
        return changed.rowcount == 1

    def _end(self, job: Job, **values) -> bool:
        with self._engine.begin() as db:
            changed = db.execute(
                sa.update(jobs)
                .where(self._mine(job))
                .values(text="", finished=self._clock(), **values)
            )
            if changed.rowcount:
                db.execute(sa.delete(job_files).where(job_files.c.job_id == job.job_id))
        return changed.rowcount == 1

    def done(self, job: Job) -> bool:
        return self._end(job, state="done", error=None)

    def failed(self, job: Job, error: str) -> bool:
        """Try again later, waiting longer each time. Returns True when it has given up."""
        if job.attempts >= MAX_ATTEMPTS:
            return self._end(job, state="failed", error=error)
        wait = 2.0**job.attempts * random.uniform(0.5, 1.5)  # noqa: S311  spreads retries out
        with self._engine.begin() as db:
            db.execute(
                sa.update(jobs)
                .where(self._mine(job))
                .values(state="queued", not_before=self._clock() + wait, error=error)
            )
        return False

    def busy_cases(self, tenant_id: str) -> set[str]:
        query = sa.select(jobs.c.case_id).where(
            jobs.c.tenant_id == tenant_id, jobs.c.state.in_(("queued", "running"))
        )
        with self._engine.connect() as db:
            return set(db.execute(query).scalars())

    def counts(self) -> dict[str, float]:
        """For monitoring: jobs in each state and how long the oldest has waited."""
        with self._engine.connect() as db:
            rows = db.execute(sa.select(jobs.c.state, sa.func.count()).group_by(jobs.c.state))
            found = {state: 0 for state in ("queued", "running", "done", "failed")} | {
                state: count for state, count in rows
            }
            oldest = db.execute(
                sa.select(sa.func.min(jobs.c.created)).where(jobs.c.state == "queued")
            ).scalar()
        return found | {"oldest_wait": max(0.0, self._clock() - oldest) if oldest else 0.0}
