"""Every table, and the two promises the database keeps by itself:

- one compensation row per order (a unique key), so racing requests cannot both win;
- audit rows cannot be changed or deleted (triggers).

Runs on PostgreSQL, and on SQLite for tests and for a single computer.
"""

import sqlite3
import time

import sqlalchemy as sa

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
    sa.Column("closed_at", sa.String),
    sa.Column("note", sa.Text, nullable=False, default=""),  # the planner's words, for reviewers
    sa.Index("cases_by_order", "tenant_id", "order_id"),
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
    sa.Index("audit_by_case", "tenant_id", "case_id"),
)

# The conversation as each side saw it.
messages = sa.Table(
    "messages",
    meta,
    sa.Column("message_id", sa.String, primary_key=True),
    sa.Column("tenant_id", sa.String, nullable=False),
    sa.Column("case_id", sa.String, nullable=False),
    sa.Column("sender", sa.String, nullable=False),  # customer, adrian or person
    sa.Column("text", sa.Text, nullable=False),
    sa.Column("attached", sa.String, nullable=False, default=""),
    sa.Column("at", sa.String, nullable=False),
    sa.Index("messages_by_case", "tenant_id", "case_id"),
)

# Work for the background workers.
jobs = sa.Table(
    "jobs",
    meta,
    sa.Column("job_id", sa.String, primary_key=True),
    sa.Column("tenant_id", sa.String, nullable=False),
    sa.Column("customer_id", sa.String, nullable=False),
    sa.Column("order_id", sa.String, nullable=False),
    sa.Column("case_id", sa.String, nullable=False),
    sa.Column("text", sa.Text, nullable=False),
    sa.Column("state", sa.String, nullable=False),  # queued, running, done or failed
    sa.Column("attempts", sa.Integer, nullable=False, default=0),
    sa.Column("worker", sa.String),
    sa.Column("not_before", sa.Float, nullable=False),
    sa.Column("lease_until", sa.Float, nullable=False, default=0),
    sa.Column("created", sa.Float, nullable=False),
    sa.Column("finished", sa.Float),
    sa.Column("error", sa.String),
    sa.Index("jobs_waiting", "state", "not_before"),
    # Two workers never handle the same order at once.
    sa.Index(
        "one_running_job_per_order",
        "tenant_id",
        "order_id",
        unique=True,
        sqlite_where=sa.text("state = 'running'"),
        postgresql_where=sa.text("state = 'running'"),
    ),
)
# What came with the message. Deleted as soon as the job is over.
job_files = sa.Table(
    "job_files",
    meta,
    sa.Column("job_id", sa.String, primary_key=True),
    sa.Column("kind", sa.String, primary_key=True),  # photo, audio or bill
    sa.Column("data", sa.LargeBinary, nullable=False),
)

users = sa.Table(
    "users",
    meta,
    sa.Column("tenant_id", sa.String, primary_key=True),
    sa.Column("name", sa.String, primary_key=True),
    sa.Column("role", sa.String, nullable=False),  # customer, reviewer or manager
    sa.Column("customer_id", sa.String),
    sa.Column("password", sa.String, nullable=False),
    sa.Column("notice_accepted", sa.String),
)
sessions = sa.Table(
    "sessions",
    meta,
    sa.Column("token_hash", sa.String, primary_key=True),
    sa.Column("tenant_id", sa.String, nullable=False),
    sa.Column("name", sa.String, nullable=False),
    sa.Column("expires", sa.Float, nullable=False),
)
limits = sa.Table(
    "limits",
    meta,
    sa.Column("key", sa.String, primary_key=True),
    sa.Column("window", sa.Integer, primary_key=True),
    sa.Column("count", sa.Integer, nullable=False),
)

# How far each company lets ADRIAN go. No row means the company file's starting level.
autonomy = sa.Table(
    "autonomy",
    meta,
    sa.Column("tenant_id", sa.String, primary_key=True),
    sa.Column("claim_type", sa.String, primary_key=True),
    sa.Column("level", sa.Integer, nullable=False),
    sa.Column("changed_at", sa.String, nullable=False),
    sa.Column("changed_by", sa.String, nullable=False),
)
controls = sa.Table(
    "controls",
    meta,
    sa.Column("tenant_id", sa.String, primary_key=True),
    sa.Column("stopped", sa.Boolean, nullable=False),
)
# What a person decided, next to what ADRIAN proposed. The only thing ADRIAN may learn from.
reviews = sa.Table(
    "reviews",
    meta,
    sa.Column("tenant_id", sa.String, primary_key=True),
    sa.Column("case_id", sa.String, primary_key=True),
    sa.Column("kind", sa.String, primary_key=True),  # decision or spot_check
    sa.Column("claim_type", sa.String, nullable=False),
    sa.Column("proposed", sa.String),  # empty when ADRIAN proposed nothing
    sa.Column("decided", sa.String, nullable=False),
    sa.Column("agreed", sa.Boolean),
    sa.Column("confirmed_type", sa.String),  # the claim type a person confirmed
    sa.Column("by", sa.String, nullable=False),
    sa.Column("at", sa.String, nullable=False),
)

# Learning from confirmed outcomes. A lesson is the message as numbers, never as words.
lessons = sa.Table(
    "lessons",
    meta,
    sa.Column("tenant_id", sa.String, primary_key=True),
    sa.Column("case_id", sa.String, primary_key=True),
    sa.Column("vector", sa.LargeBinary, nullable=False),
    sa.Column("claim_type", sa.String, nullable=False),
    sa.Column("by", sa.String, nullable=False),
    sa.Column("at", sa.String, nullable=False),
)
learned = sa.Table(
    "learned",
    meta,
    sa.Column("tenant_id", sa.String, primary_key=True),
    sa.Column("version", sa.Integer, primary_key=True),
    sa.Column("weights", sa.LargeBinary, nullable=False),
    sa.Column("lessons", sa.Integer, nullable=False),
    sa.Column("exam_score", sa.Float, nullable=False),
    sa.Column("active", sa.Boolean, nullable=False),
    sa.Column("at", sa.String, nullable=False),
)
# One row per message handled, for monitoring. It holds no customer words.
runs = sa.Table(
    "runs",
    meta,
    sa.Column("run_id", sa.String, primary_key=True),
    sa.Column("tenant_id", sa.String, nullable=False),
    sa.Column("at", sa.Float, nullable=False),
    sa.Column("waited", sa.Float, nullable=False),
    sa.Column("seconds", sa.Float, nullable=False),
    sa.Column("steps", sa.Text, nullable=False),
    sa.Column("action", sa.String, nullable=False),
    sa.Column("claim_type", sa.String, nullable=False),
    sa.Column("sure", sa.Boolean, nullable=False),
    sa.Column("failures", sa.Text, nullable=False),
    sa.Index("runs_by_time", "tenant_id", "at"),
)
# Messages from store platforms that were already handled.
webhooks = sa.Table(
    "webhooks",
    meta,
    sa.Column("tenant_id", sa.String, primary_key=True),
    sa.Column("webhook_id", sa.String, primary_key=True),
    sa.Column("at", sa.String, nullable=False),
)

_GUARDS = {
    "sqlite": [
        f"CREATE TRIGGER IF NOT EXISTS audit_no_{verb.lower()} BEFORE {verb} ON audit "
        "BEGIN SELECT RAISE(ABORT, 'audit log is append-only'); END"
        for verb in ("UPDATE", "DELETE")
    ],
    "postgresql": [
        "CREATE OR REPLACE FUNCTION audit_is_append_only() RETURNS trigger AS "
        "$$ BEGIN RAISE EXCEPTION 'audit log is append-only'; END $$ LANGUAGE plpgsql",
        "CREATE OR REPLACE TRIGGER audit_no_change BEFORE UPDATE OR DELETE OR TRUNCATE ON audit "
        "FOR EACH STATEMENT EXECUTE FUNCTION audit_is_append_only()",
    ],
}


class OldDatabase(RuntimeError):
    """The database was made by an earlier version of ADRIAN."""


def use_wal(connection, patience: float = 15) -> None:
    """Let readers work while something is written.

    SQLite does not wait for a lock when it changes this setting, so waiting is done here.
    """
    end = time.monotonic() + patience
    while True:
        try:
            connection.execute("PRAGMA journal_mode=WAL")
            return
        except sqlite3.OperationalError as error:
            if "locked" not in str(error) or time.monotonic() > end:
                raise
            time.sleep(0.05)


def connect(url: str) -> sa.Engine:
    """Open the database and create anything that is missing."""
    lite = url.startswith("sqlite")
    engine = sa.create_engine(
        url, connect_args={"timeout": 15} if lite else {}, pool_pre_ping=not lite
    )
    if lite:

        @sa.event.listens_for(engine, "connect")
        def readers_do_not_block(connection, _):
            use_wal(connection)

    with engine.begin() as db:
        # Several programs may start at once. Only one creates the tables.
        db.exec_driver_sql("BEGIN IMMEDIATE" if lite else "SELECT pg_advisory_xact_lock(150815)")
        meta.create_all(db)
        for guard in _GUARDS[engine.dialect.name]:
            db.execute(sa.text(guard))
    found = sa.inspect(engine)
    for table in meta.sorted_tables:
        missing = set(table.columns.keys()) - {c["name"] for c in found.get_columns(table.name)}
        if missing:
            raise OldDatabase(
                f"{table.name} has no {', '.join(sorted(missing))}: use a new database"
            )
    return engine
