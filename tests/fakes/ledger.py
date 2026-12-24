"""An in-memory stand-in for the owner's crawl ledger (`datasetdna/crawl/checkpoint.py`).

Only what the crawler's tests need, following the contract's rules (docs/contracts/
checkpoint.md): one open run per hub, ``should_fetch``, cursors and per-run bytes. No
SQLite, no transactions, no durability: those are the owner's module's job, tested in
``tests/unit/test_checkpoint.py``. One crawler test also runs on the real ledger.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class FakeRecord:
    hub: str
    dataset_id: str
    version: str
    status: str
    reason: str
    n_bytes: int
    sha256: str | None


class FakeLedger:
    def __init__(self) -> None:
        self.runs: dict[int, tuple[str, bool]] = {}  # run -> (hub, finished)
        self.records: dict[tuple[str, str], FakeRecord] = {}
        self.events: list[tuple[int, FakeRecord]] = []
        self.cursors: dict[str, str] = {}

    def start_run(self, hub: str) -> int:
        for run, (h, done) in self.runs.items():
            if h == hub and not done:
                return run
        run = len(self.runs) + 1
        self.runs[run] = (hub, False)
        return run

    def finish_run(self, run_id: int) -> None:
        hub, done = self.runs[run_id]
        assert not done
        self.runs[run_id] = (hub, True)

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
    ) -> FakeRecord:
        hub, done = self.runs[run_id]
        assert not done and status in ("ok", "skipped", "failed") and dataset_id and version
        assert status == "ok" or reason
        rec = FakeRecord(hub, dataset_id, version, status, reason, n_bytes, sha256)
        self.records[(hub, dataset_id)] = rec
        self.events.append((run_id, rec))
        if cursor is not None:
            self.cursors[hub] = cursor
        return rec

    def get(self, hub: str, dataset_id: str) -> FakeRecord | None:
        return self.records.get((hub, dataset_id))

    def should_fetch(self, hub: str, dataset_id: str, version: str) -> bool:
        r = self.records.get((hub, dataset_id))
        return r is None or r.version != version or r.status == "failed"

    def cursor(self, hub: str) -> str | None:
        return self.cursors.get(hub)

    def bytes_downloaded(self, run_id: int) -> int:
        return sum(r.n_bytes for run, r in self.events if run == run_id)
