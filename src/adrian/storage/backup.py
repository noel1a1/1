"""Save and restore the whole database.

    python -m adrian backup FILE
    python -m adrian restore FILE

A backup is always a little old. Refunds made after it are missing from it, so a restored ADRIAN
could pay them again. Restoring therefore stops all automatic payouts, for every company, until a
manager has compared the records with the store and starts them again. It also signs everyone out.
"""

import os
import shutil
import sqlite3
import subprocess
from contextlib import closing
from pathlib import Path

import sqlalchemy as sa

from adrian.settings import load_companies
from adrian.storage.control import Control
from adrian.storage.store import Store
from adrian.storage.tables import connect, sessions


class BackupError(RuntimeError):
    pass


def _tool(name: str) -> str:
    folder = os.environ.get("ADRIAN_PG_BIN")
    found = shutil.which(name, path=folder) if folder else shutil.which(name)
    if not found:
        raise BackupError(f"{name} was not found. Install the PostgreSQL client programs.")
    return found


def _run(name: str, url: sa.URL, *args: str) -> None:
    address = url.set(drivername="postgresql", password=None)
    where = address.render_as_string(hide_password=False)
    secret = {"PGPASSWORD": url.password} if url.password else {}  # never on the command line
    done = subprocess.run(  # noqa: S603
        [_tool(name), "--dbname", where, *args], capture_output=True, env=os.environ | secret
    )
    if done.returncode:
        problem = done.stderr.decode(errors="replace")[-300:]
        if "unrecognized configuration parameter" in problem:  # nothing was restored
            problem += (
                " The PostgreSQL client programs are newer than the database server. Use ones of the"
                " same version, and name their folder in ADRIAN_PG_BIN."
            )
        raise BackupError(f"{name} failed: {problem}")


def save(database: str, file: Path) -> None:
    """A complete copy at one moment. ADRIAN may keep running meanwhile."""
    url = sa.make_url(database)
    if file.exists():
        raise BackupError(f"{file} already exists")
    part = file.with_name(file.name + ".part")
    part.unlink(missing_ok=True)
    if url.get_backend_name() == "sqlite":
        if not Path(url.database).exists():
            raise BackupError("there is no database yet")
        with closing(sqlite3.connect(url.database)) as old, closing(sqlite3.connect(part)) as new:
            old.backup(new)
            if new.execute("PRAGMA integrity_check").fetchone() != ("ok",):
                raise BackupError("the copy is damaged")
    else:
        _run("pg_dump", url, "--format=custom", "--no-owner", "--file", str(part))
    part.rename(file)  # a half-written file never looks like a backup


def restore(file: Path, database: str) -> None:
    """Into an empty place only, so that nothing is ever overwritten."""
    url = sa.make_url(database)
    if not file.exists():
        raise BackupError(f"{file} does not exist")
    if url.get_backend_name() == "sqlite":
        target = Path(url.database)
        if target.exists():
            raise BackupError(f"{target} already exists. Move it away first.")
        shutil.copyfile(file, target)
    else:
        engine = sa.create_engine(database)
        used = sa.inspect(engine).get_table_names()
        engine.dispose()
        if used:
            raise BackupError("the database is not empty. Restore into a new one.")
        _run("pg_restore", url, "--no-owner", "--single-transaction", str(file))
    engine = connect(database)
    try:
        with engine.begin() as db:
            db.execute(sa.delete(sessions))
        for name, company in load_companies().items():
            Control(Store(engine, name), company).set_stopped(True, "restored from a backup")
    finally:
        engine.dispose()
