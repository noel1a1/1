"""Where unfinished claims keep their place, so a crash does not lose them.

LangGraph writes a snapshot after each step. The rows are deleted as soon as a claim is finished.
"""

import inspect
import sqlite3
from pathlib import Path

from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer
from langgraph.checkpoint.sqlite import SqliteSaver

from adrian.domain import models

# Only our own types may be rebuilt from the file, so a tampered row cannot run other code.
_OURS = [
    (models.__name__, name)
    for name, kind in inspect.getmembers(models, inspect.isclass)
    if kind.__module__ == models.__name__
]


def open_progress(path: Path) -> SqliteSaver:
    connection = sqlite3.connect(path, check_same_thread=False, timeout=15)
    saver = SqliteSaver(connection, serde=JsonPlusSerializer(allowed_msgpack_modules=_OURS))
    saver.setup()
    return saver
