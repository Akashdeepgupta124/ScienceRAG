"""Records what the system does, in a local SQLite file.

    with span("retrieve", chapter="Heredity") as s:
        ...
        s.set(found=7)

Spans nest: one opened inside another becomes its child, and everything under
one root shares a run id. Large texts go in `s.detail`, which is stored apart
so that the dashboard can read thousands of spans quickly. If the file cannot be
written, the work goes on without being recorded.
"""
import json
import logging
import sqlite3
import time
import uuid
from contextlib import closing, contextmanager
from contextvars import ContextVar

from . import paths

SCHEMA = """
CREATE TABLE IF NOT EXISTS spans (
    id TEXT PRIMARY KEY, run TEXT NOT NULL, parent TEXT, name TEXT NOT NULL,
    started REAL NOT NULL, seconds REAL, status TEXT NOT NULL, error TEXT,
    attributes TEXT NOT NULL, detail TEXT NOT NULL);
CREATE INDEX IF NOT EXISTS spans_by_run ON spans (run);
CREATE INDEX IF NOT EXISTS spans_by_start ON spans (started);
CREATE TABLE IF NOT EXISTS scores (
    question TEXT NOT NULL, metric TEXT NOT NULL, value REAL, error TEXT,
    seconds REAL NOT NULL, created REAL NOT NULL, PRIMARY KEY (question, metric));
CREATE TABLE IF NOT EXISTS gpu (
    time REAL PRIMARY KEY, utilization REAL, memory_mb REAL, temperature REAL, watts REAL);
"""

_current = ContextVar("current_span", default=None)


class Span:
    def __init__(self, name, parent, attributes):
        self.id = uuid.uuid4().hex
        self.name = name
        self.parent = parent.id if parent else None
        self.run = parent.run if parent else self.id
        self.attributes = attributes
        self.detail = {}

    def set(self, **attributes):
        self.attributes.update(attributes)


def execute(sql, parameters=()):
    """Run one statement and return its rows as dictionaries."""
    paths.TRACES.parent.mkdir(exist_ok=True)
    with closing(sqlite3.connect(paths.TRACES, timeout=30)) as db, db:
        db.row_factory = sqlite3.Row
        db.executescript(SCHEMA)
        return [dict(row) for row in db.execute(sql, parameters)]


def record(sql, parameters=()):
    """Like execute, but a failure is only logged: recording must never stop the work."""
    try:
        execute(sql, parameters)
    except (sqlite3.Error, OSError) as error:
        logging.warning("Trace not recorded: %s", error)


@contextmanager
def span(name, **attributes):
    """Record the enclosed work. Errors are recorded and raised again."""
    parent = _current.get()
    current = Span(name, parent, attributes)
    started, clock = time.time(), time.perf_counter()
    record("INSERT INTO spans VALUES (?, ?, ?, ?, ?, NULL, 'running', NULL, ?, '{}')",
           (current.id, current.run, current.parent, name, started, _dump(attributes)))
    _current.set(current)
    status, error = "ok", None
    try:
        yield current
    except GeneratorExit:  # the page was closed or Stop was pressed
        status = "stopped"
        raise
    except BaseException as exception:
        status, error = "error", str(exception) or type(exception).__name__
        raise
    finally:
        _current.set(parent)
        record("UPDATE spans SET seconds = ?, status = ?, error = ?, attributes = ?, detail = ? WHERE id = ?",
               (time.perf_counter() - clock, status, error, _dump(current.attributes), _dump(current.detail), current.id))


def save_score(question, metric, value, error, seconds):
    execute("INSERT OR REPLACE INTO scores VALUES (?, ?, ?, ?, ?, ?)",
            (question, metric, value, error, seconds, time.time()))


def _dump(value):
    return json.dumps(value, ensure_ascii=False)
