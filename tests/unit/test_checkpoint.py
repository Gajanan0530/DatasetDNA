"""Contract tests for the crawl ledger (docs/contracts/checkpoint.md, loop 16).

Skipped until the owner writes ``datasetdna/crawl/checkpoint.py``; ``make test-owner`` runs
them strictly.
"""

from __future__ import annotations

import sqlite3
from collections.abc import Iterator
from datetime import UTC, datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import pytest

from tests.owner import import_owner_module

pytestmark = pytest.mark.owner_pending
ck = import_owner_module("datasetdna.crawl.checkpoint")

T0 = datetime(2026, 12, 24, 10, 0, tzinfo=UTC)


class Clock:
    """A clock that moves one second per call."""

    def __init__(self, start: datetime = T0) -> None:
        self.now = start

    def __call__(self) -> datetime:
        self.now += timedelta(seconds=1)
        return self.now


@pytest.fixture
def path(tmp_path: Path) -> Path:
    return tmp_path / "ledger" / "crawl.sqlite"  # parent folder does not exist yet


@pytest.fixture
def ledger(path: Path) -> Iterator[Any]:
    with ck.Ledger(path, clock=Clock()) as led:
        yield led


def table_rows(path: Path, table: str) -> list[tuple[Any, ...]]:
    con = sqlite3.connect(path)
    try:
        return list(con.execute(f"SELECT * FROM {table}"))
    finally:
        con.close()


# --------------------------------------------------------------------------- storage


def test_statuses() -> None:
    assert ck.STATUSES == ("ok", "skipped", "failed")


def test_creates_file_and_tables(path: Path) -> None:
    with ck.Ledger(path, clock=Clock()):
        pass
    con = sqlite3.connect(path)
    names = {r[0] for r in con.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    con.close()
    assert {"runs", "datasets", "events", "cursors"} <= names


def test_record_fields_and_time(ledger: Any) -> None:
    run = ledger.start_run("openml")
    rec = ledger.record(run, "31", "1", "ok", n_bytes=1200, sha256="ab" * 32)
    assert rec == ck.Record(
        hub="openml",
        dataset_id="31",
        version="1",
        status="ok",
        reason="",
        n_bytes=1200,
        sha256="ab" * 32,
        updated_at=rec.updated_at,
    )
    assert datetime.fromisoformat(rec.updated_at).utcoffset() == timedelta(0)
    assert ledger.get("openml", "31") == rec
    assert ledger.get("openml", "32") is None
    assert ledger.get("uci", "31") is None


def test_times_are_stored_in_utc(path: Path) -> None:
    ist = timezone(timedelta(hours=5, minutes=30))
    with ck.Ledger(path, clock=lambda: datetime(2026, 12, 24, 15, 30, tzinfo=ist)) as led:
        rec = led.record(led.start_run("uci"), "1", "1994", "ok")
    assert rec.updated_at == "2026-12-24T10:00:00+00:00"


def test_a_naive_clock_is_refused(path: Path) -> None:
    naive = datetime(2026, 12, 24, 12, 0)  # no tzinfo
    with ck.Ledger(path, clock=lambda: naive) as led, pytest.raises(ValueError):
        led.start_run("uci")


# --------------------------------------------------------------------------- runs


def test_runs_resume_until_finished(ledger: Any) -> None:
    a = ledger.start_run("openml")
    assert ledger.start_run("openml") == a  # still open: resume
    b = ledger.start_run("uci")
    assert b != a  # one open run per hub
    ledger.finish_run(a)
    c = ledger.start_run("openml")
    assert c > b > a


def test_finish_run_errors(ledger: Any) -> None:
    run = ledger.start_run("openml")
    ledger.finish_run(run)
    with pytest.raises(ValueError):
        ledger.finish_run(run)
    with pytest.raises(ValueError):
        ledger.finish_run(run + 99)


def test_open_run_and_bytes_survive_reopen(path: Path) -> None:
    with ck.Ledger(path, clock=Clock()) as led:
        run = led.start_run("openml")
        led.record(run, "31", "1", "ok", n_bytes=500, cursor="10")
    with ck.Ledger(path, clock=Clock()) as led:
        assert led.start_run("openml") == run
        assert led.bytes_downloaded(run) == 500
        assert led.cursor("openml") == "10"
        assert led.get("openml", "31") is not None


# --------------------------------------------------------------------------- recording


@pytest.mark.parametrize(
    "kwargs",
    [
        {"dataset_id": "", "version": "1", "status": "ok"},
        {"dataset_id": "31", "version": "", "status": "ok"},
        {"dataset_id": "31", "version": "1", "status": "done"},
        {"dataset_id": "31", "version": "1", "status": "ok", "n_bytes": -1},
        {"dataset_id": "31", "version": "1", "status": "skipped"},
        {"dataset_id": "31", "version": "1", "status": "failed"},
    ],
)
def test_bad_records_raise_and_write_nothing(ledger: Any, path: Path, kwargs: Any) -> None:
    run = ledger.start_run("openml")
    with pytest.raises(ValueError):
        ledger.record(run, cursor="5", **kwargs)
    assert table_rows(path, "datasets") == []
    assert table_rows(path, "events") == []
    assert ledger.cursor("openml") is None


def test_record_into_unknown_or_finished_run_raises(ledger: Any) -> None:
    run = ledger.start_run("openml")
    with pytest.raises(ValueError):
        ledger.record(run + 99, "31", "1", "ok")
    ledger.finish_run(run)
    with pytest.raises(ValueError):
        ledger.record(run, "31", "1", "ok")


def test_record_uses_the_runs_hub(ledger: Any) -> None:
    run = ledger.start_run("pmlb")
    ledger.record(run, "adult", "abc123", "skipped", reason="licence")
    assert ledger.get("pmlb", "adult").status == "skipped"
    assert ledger.get("openml", "adult") is None


def test_latest_record_replaces_but_events_append(ledger: Any, path: Path) -> None:
    run = ledger.start_run("openml")
    ledger.record(run, "31", "1", "failed", reason="timeout")
    ledger.record(run, "31", "1", "ok", n_bytes=700)
    assert ledger.get("openml", "31").status == "ok"
    assert len(table_rows(path, "datasets")) == 1
    assert len(table_rows(path, "events")) == 2


def test_cursor_moves_only_when_given(ledger: Any) -> None:
    run = ledger.start_run("openml")
    assert ledger.cursor("openml") is None
    ledger.record(run, "31", "1", "ok", cursor="100")
    ledger.record(run, "32", "1", "ok")
    assert ledger.cursor("openml") == "100"
    ledger.record(run, "33", "1", "ok", cursor="200")
    assert ledger.cursor("openml") == "200"
    assert ledger.cursor("uci") is None


def test_record_is_atomic(ledger: Any, path: Path) -> None:
    """A failure in the middle of record's writes keeps none of them (guarantee 1)."""
    run = ledger.start_run("openml")
    ledger.record(run, "31", "1", "failed", reason="timeout", cursor="1")
    con = sqlite3.connect(path)
    con.execute(
        "CREATE TRIGGER boom BEFORE INSERT ON events BEGIN SELECT RAISE(ABORT, 'disk on fire'); END"
    )
    con.commit()
    con.close()
    before = (table_rows(path, "datasets"), table_rows(path, "events"))
    with pytest.raises(sqlite3.Error):
        ledger.record(run, "31", "2", "ok", n_bytes=9, cursor="2")
    assert (table_rows(path, "datasets"), table_rows(path, "events")) == before
    assert ledger.cursor("openml") == "1"
    assert ledger.get("openml", "31").version == "1"


# --------------------------------------------------------------------------- reading


def test_should_fetch_rules(ledger: Any) -> None:
    run = ledger.start_run("openml")
    assert ledger.should_fetch("openml", "31", "1")  # never seen
    ledger.record(run, "31", "1", "ok")
    assert not ledger.should_fetch("openml", "31", "1")  # done
    assert ledger.should_fetch("openml", "31", "2")  # changed on the hub
    ledger.record(run, "40", "1", "skipped", reason="too_big")
    assert not ledger.should_fetch("openml", "40", "1")  # a decision, not retried
    assert ledger.should_fetch("openml", "40", "3")
    ledger.record(run, "50", "1", "failed", reason="timeout")
    assert ledger.should_fetch("openml", "50", "1")  # bad luck: retried
    assert ledger.should_fetch("uci", "31", "1")  # other hub


def test_bytes_are_per_run_and_count_refetches(ledger: Any) -> None:
    a = ledger.start_run("openml")
    assert ledger.bytes_downloaded(a) == 0
    ledger.record(a, "31", "1", "ok", n_bytes=100)
    ledger.record(a, "31", "2", "ok", n_bytes=150)  # re-download of a new version
    ledger.record(a, "32", "1", "failed", reason="bad parquet", n_bytes=40)
    assert ledger.bytes_downloaded(a) == 290
    b = ledger.start_run("uci")
    ledger.record(b, "1", "1994", "ok", n_bytes=7)
    assert ledger.bytes_downloaded(a) == 290
    assert ledger.bytes_downloaded(b) == 7
    with pytest.raises(ValueError):
        ledger.bytes_downloaded(b + 99)


def test_counts(ledger: Any) -> None:
    assert ledger.counts() == {"ok": 0, "skipped": 0, "failed": 0}
    a = ledger.start_run("openml")
    ledger.record(a, "31", "1", "failed", reason="timeout")
    ledger.record(a, "31", "1", "ok")  # latest record counts, not events
    ledger.record(a, "40", "1", "skipped", reason="licence")
    b = ledger.start_run("uci")
    ledger.record(b, "1", "1994", "ok")
    assert ledger.counts("openml") == {"ok": 1, "skipped": 1, "failed": 0}
    assert ledger.counts("uci") == {"ok": 1, "skipped": 0, "failed": 0}
    assert ledger.counts() == {"ok": 2, "skipped": 1, "failed": 0}
    assert ledger.counts("pmlb") == {"ok": 0, "skipped": 0, "failed": 0}


def test_stores_metadata_only(ledger: Any, path: Path) -> None:
    """Every stored text is one the caller passed in, or a time (guarantee 4)."""
    run = ledger.start_run("openml")
    ledger.record(run, "31", "1", "skipped", reason="too_big", n_bytes=3, cursor="c1")
    allowed = {"openml", "31", "1", "skipped", "too_big", "c1"}
    con = sqlite3.connect(path)
    texts: list[str] = []
    tables = [r[0] for r in con.execute("SELECT name FROM sqlite_master WHERE type='table'")]
    for table in tables:
        if table.startswith("sqlite_"):  # SQLite's own bookkeeping
            continue
        for row in con.execute(f"SELECT * FROM {table}"):
            texts += [v for v in row if isinstance(v, str)]
    con.close()
    for t in texts:
        assert t in allowed or t.startswith("2026-12-24T"), t
