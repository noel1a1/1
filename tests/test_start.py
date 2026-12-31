"""Starting up: several programs at once, and a worker that dies."""

import sqlite3
import sys
import threading
import time
from concurrent.futures import ProcessPoolExecutor

import pytest
import sqlalchemy as sa

from adrian.__main__ import keep_running
from adrian.storage.tables import OldDatabase, connect, meta


def open_and_count(url):
    return len(sa.inspect(connect(url)).get_table_names())


def test_programs_may_start_together_on_a_new_database(database):
    with ProcessPoolExecutor(4) as pool:
        counts = list(pool.map(open_and_count, [database] * 8))
    assert counts == [len(meta.tables)] * 8


def test_starting_waits_for_a_locked_file(tmp_path):
    path = tmp_path / "new.db"
    busy = sqlite3.connect(path, isolation_level=None, check_same_thread=False)
    busy.execute("CREATE TABLE x (y)")
    busy.execute("BEGIN EXCLUSIVE")
    threading.Timer(0.5, lambda: busy.execute("COMMIT")).start()
    assert open_and_count(f"sqlite:///{path}") > len(meta.tables)
    busy.close()


def test_a_database_from_an_older_version_is_refused(database):
    engine = sa.create_engine(database)
    with engine.begin() as db:
        db.execute(sa.text("CREATE TABLE cases (case_id VARCHAR)"))
    with pytest.raises(OldDatabase, match="cases"):
        connect(database)
    engine.dispose()


def test_a_dead_worker_is_started_again(tmp_path):
    seen, stop = tmp_path / "starts", threading.Event()
    code = f"open(r'{seen}', 'a').write('x'); raise SystemExit(1)"
    keeper = threading.Thread(target=keep_running, args=([sys.executable, "-c", code], stop, 0.01))
    keeper.start()
    end = time.time() + 20
    while time.time() < end and (not seen.exists() or len(seen.read_text()) < 2):
        time.sleep(0.1)
    stop.set()
    keeper.join(10)
    assert len(seen.read_text()) >= 2 and not keeper.is_alive()
