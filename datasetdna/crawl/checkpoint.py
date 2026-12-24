"""A SQLite crawl ledger: per-dataset state, per-hub cursors, runs and an event log.

Contract: docs/contracts/checkpoint.md (v1.0). Brief: docs/briefs/checkpoint.md.
Makes crawls resumable and incremental, and tracks the download budget. Metadata only:
no column ever holds a cell value from a crawled table.
"""

from __future__ import annotations

import sqlite3
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

STATUSES: tuple[str, ...] = ("ok", "skipped", "failed")

_SCHEMA = """
CREATE TABLE IF NOT EXISTS runs (
    run_id INTEGER PRIMARY KEY AUTOINCREMENT,
    hub TEXT NOT NULL,
    started_at TEXT NOT NULL,
    finished_at TEXT
);
CREATE TABLE IF NOT EXISTS datasets (
    hub TEXT NOT NULL,
    dataset_id TEXT NOT NULL,
    version TEXT NOT NULL,
    status TEXT NOT NULL,
    reason TEXT NOT NULL,
    n_bytes INTEGER NOT NULL,
    sha256 TEXT,
    updated_at TEXT NOT NULL,
    PRIMARY KEY (hub, dataset_id)
);
CREATE TABLE IF NOT EXISTS events (
    event_id INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id INTEGER NOT NULL,
    hub TEXT NOT NULL,
    dataset_id TEXT NOT NULL,
    version TEXT NOT NULL,
    status TEXT NOT NULL,
    n_bytes INTEGER NOT NULL,
    at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS cursors (
    hub TEXT PRIMARY KEY,
    cursor TEXT NOT NULL
);
"""


def _utc_now() -> datetime:
    return datetime.now(UTC)


@dataclass(frozen=True)
class Record:
    """The latest known state of one dataset."""

    hub: str
    dataset_id: str
    version: str
    status: str
    reason: str
    n_bytes: int
    sha256: str | None
    updated_at: str


class Ledger:
    """The crawler's memory, kept in one SQLite file."""

    def __init__(self, path: str | Path, *, clock: Callable[[], datetime] = _utc_now) -> None:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        self._clock = clock
        self._con = sqlite3.connect(p)
        self._con.executescript(_SCHEMA)
        self._con.commit()

    def close(self) -> None:
        self._con.close()

    def __enter__(self) -> Ledger:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def _now(self) -> str:
        now = self._clock()
        if now.tzinfo is None:
            raise ValueError("clock() must return an aware datetime, got a naive one")
        return now.astimezone(UTC).isoformat()

    # ----------------------------------------------------------------- runs

    def start_run(self, hub: str) -> int:
        row = self._con.execute(
            "SELECT run_id FROM runs WHERE hub = ? AND finished_at IS NULL "
            "ORDER BY run_id DESC LIMIT 1",
            (hub,),
        ).fetchone()
        if row is not None:
            return int(row[0])
        with self._con:
            cur = self._con.execute(
                "INSERT INTO runs (hub, started_at, finished_at) VALUES (?, ?, NULL)",
                (hub, self._now()),
            )
        if cur.lastrowid is None:
            raise RuntimeError("INSERT INTO runs did not report a rowid")
        return cur.lastrowid

    def finish_run(self, run_id: int) -> None:
        row = self._con.execute(
            "SELECT finished_at FROM runs WHERE run_id = ?", (run_id,)
        ).fetchone()
        if row is None or row[0] is not None:
            raise ValueError(f"unknown or already-finished run: {run_id!r}")
        with self._con:
            self._con.execute(
                "UPDATE runs SET finished_at = ? WHERE run_id = ?",
                (self._now(), run_id),
            )

    def _open_run_hub(self, run_id: int) -> str:
        row = self._con.execute(
            "SELECT hub, finished_at FROM runs WHERE run_id = ?", (run_id,)
        ).fetchone()
        if row is None:
            raise ValueError(f"unknown run: {run_id!r}")
        hub, finished_at = row
        if finished_at is not None:
            raise ValueError(f"run is already finished: {run_id!r}")
        return str(hub)

    # ------------------------------------------------------------ recording

    def record(
        self,
        run_id: int,
        dataset_id: str,
        version: str,
        status: str,
        *,
        reason: str = "",
        n_bytes: int = 0,
        sha256: str | None = None,
        cursor: str | None = None,
    ) -> Record:
        hub = self._open_run_hub(run_id)
        if not dataset_id:
            raise ValueError("dataset_id must not be empty")
        if not version:
            raise ValueError("version must not be empty")
        if status not in STATUSES:
            raise ValueError(f"status must be one of {STATUSES}, got {status!r}")
        if n_bytes < 0:
            raise ValueError("n_bytes must not be negative")
        if status in ("skipped", "failed") and not reason:
            raise ValueError(f"status {status!r} needs a reason")

        updated_at = self._now()
        with self._con:
            self._con.execute(
                "INSERT OR REPLACE INTO datasets "
                "(hub, dataset_id, version, status, reason, n_bytes, sha256, updated_at) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                (hub, dataset_id, version, status, reason, n_bytes, sha256, updated_at),
            )
            self._con.execute(
                "INSERT INTO events (run_id, hub, dataset_id, version, status, n_bytes, at) "
                "VALUES (?, ?, ?, ?, ?, ?, ?)",
                (run_id, hub, dataset_id, version, status, n_bytes, updated_at),
            )
            if cursor is not None:
                self._con.execute(
                    "INSERT OR REPLACE INTO cursors (hub, cursor) VALUES (?, ?)",
                    (hub, cursor),
                )
        return Record(
            hub=hub,
            dataset_id=dataset_id,
            version=version,
            status=status,
            reason=reason,
            n_bytes=n_bytes,
            sha256=sha256,
            updated_at=updated_at,
        )

    # -------------------------------------------------------------- reading

    def get(self, hub: str, dataset_id: str) -> Record | None:
        row = self._con.execute(
            "SELECT hub, dataset_id, version, status, reason, n_bytes, sha256, updated_at "
            "FROM datasets WHERE hub = ? AND dataset_id = ?",
            (hub, dataset_id),
        ).fetchone()
        return None if row is None else Record(*row)

    def should_fetch(self, hub: str, dataset_id: str, version: str) -> bool:
        rec = self.get(hub, dataset_id)
        if rec is None or rec.version != version:
            return True
        return rec.status == "failed"

    def cursor(self, hub: str) -> str | None:
        row = self._con.execute("SELECT cursor FROM cursors WHERE hub = ?", (hub,)).fetchone()
        return None if row is None else str(row[0])

    def bytes_downloaded(self, run_id: int) -> int:
        row = self._con.execute("SELECT 1 FROM runs WHERE run_id = ?", (run_id,)).fetchone()
        if row is None:
            raise ValueError(f"unknown run: {run_id!r}")
        (total,) = self._con.execute(
            "SELECT COALESCE(SUM(n_bytes), 0) FROM events WHERE run_id = ?", (run_id,)
        ).fetchone()
        return int(total)

    def counts(self, hub: str | None = None) -> dict[str, int]:
        result = dict.fromkeys(STATUSES, 0)
        if hub is None:
            rows = self._con.execute("SELECT status, COUNT(*) FROM datasets GROUP BY status")
        else:
            rows = self._con.execute(
                "SELECT status, COUNT(*) FROM datasets WHERE hub = ? GROUP BY status",
                (hub,),
            )
        for status, n in rows:
            result[status] = int(n)
        return result
