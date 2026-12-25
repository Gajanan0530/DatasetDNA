"""Feedback clicks from the UI, kept in a local SQLite file (D-074).

Each row: the pair, what the page showed (link type and parent), the click and a UTC
time. No IP address, user agent, cookie or free text is stored, so the file holds nothing
personal and no cell value. Feedback is never used for training without a new decision.
"""

from __future__ import annotations

import sqlite3
import threading
import time
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path

_SCHEMA = """
CREATE TABLE IF NOT EXISTS feedback (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    a TEXT NOT NULL,
    b TEXT NOT NULL,
    verdict TEXT NOT NULL,
    shown_edge_type TEXT NOT NULL,
    shown_parent TEXT,
    at TEXT NOT NULL
);
"""
MIN_SECONDS_BETWEEN = 10.0  # one click per pair per 10 s


class TooSoonError(Exception):
    """The same pair was rated a moment ago."""


class FeedbackStore:
    def __init__(self, path: Path, *, clock: Callable[[], float] = time.monotonic) -> None:
        self.path = path
        self._clock = clock
        self._last: dict[tuple[str, str], float] = {}
        self._lock = threading.Lock()

    def _connect(self) -> sqlite3.Connection:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        con = sqlite3.connect(self.path)
        con.executescript(_SCHEMA)
        return con

    def record(self, a: str, b: str, verdict: str, edge_type: str, parent: str | None) -> None:
        key = (min(a, b), max(a, b))
        with self._lock:
            now = self._clock()
            last = self._last.get(key)
            if last is not None and now - last < MIN_SECONDS_BETWEEN:
                raise TooSoonError
            self._last[key] = now
            con = self._connect()
            try:
                with con:
                    con.execute(
                        "INSERT INTO feedback (a, b, verdict, shown_edge_type, shown_parent, at) "
                        "VALUES (?, ?, ?, ?, ?, ?)",
                        (*key, verdict, edge_type, parent, datetime.now(UTC).isoformat()),
                    )
            finally:
                con.close()

    def count(self) -> int:
        if not self.path.exists():
            return 0
        con = sqlite3.connect(f"file:{self.path}?mode=ro", uri=True)
        try:
            return int(con.execute("SELECT COUNT(*) FROM feedback").fetchone()[0])
        except sqlite3.OperationalError:
            return 0
        finally:
            con.close()
