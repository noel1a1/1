"""Where unfinished claims keep their place, so a crash does not lose them.

LangGraph writes a snapshot after each step. The rows are deleted as soon as a claim is finished.
"""

import inspect
import sqlite3
from pathlib import Path

from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer

from adrian.domain import models
from adrian.storage.tables import use_wal

# Only our own types may be rebuilt from the file, so a tampered row cannot run other code.
_OURS = [
    (models.__name__, name)
    for name, kind in inspect.getmembers(models, inspect.isclass)
    if kind.__module__ == models.__name__
]


def open_progress(path: Path) -> BaseCheckpointSaver:
    from langgraph.checkpoint.sqlite import SqliteSaver

    connection = sqlite3.connect(path, check_same_thread=False, timeout=15)
    use_wal(connection)
    saver = SqliteSaver(connection, serde=JsonPlusSerializer(allowed_msgpack_modules=_OURS))
    saver.setup()
    return saver


def open_shared_progress(url: str) -> BaseCheckpointSaver:
    """In PostgreSQL, so that another worker can pick up where one stopped."""
    from langgraph.checkpoint.postgres import PostgresSaver
    from psycopg.rows import dict_row
    from psycopg_pool import ConnectionPool

    pool = ConnectionPool(
        url.replace("postgresql+psycopg://", "postgresql://"),
        min_size=1,
        max_size=4,
        open=True,
        kwargs={"autocommit": True, "prepare_threshold": 0, "row_factory": dict_row},
        check=ConnectionPool.check_connection,
    )
    saver = PostgresSaver(pool, serde=JsonPlusSerializer(allowed_msgpack_modules=_OURS))
    with pool.connection() as db:
        db.execute("SELECT pg_advisory_lock(150816)")  # one program prepares the tables at a time
        try:
            saver.setup()
        finally:
            db.execute("SELECT pg_advisory_unlock(150816)")
    return saver
