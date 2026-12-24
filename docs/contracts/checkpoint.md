# Contract: `datasetdna/crawl/checkpoint.py` (v1.0)

Owner writes the file. Tests: `tests/unit/test_checkpoint.py` and `tests/property/test_checkpoint_props.py`. They are skipped until the file exists; `make test-owner` runs them strictly. Brief: `docs/briefs/checkpoint.md`. Decision: D-068.

## 1. Purpose
A SQLite crawl ledger: per-dataset state, per-hub cursors, runs and an append-only event log. It makes crawls resumable and incremental, and it tracks the download budget. Metadata only.

## 2. API
```python
STATUSES: tuple[str, ...] = ("ok", "skipped", "failed")

@dataclass(frozen=True)
class Record:
    hub: str
    dataset_id: str
    version: str
    status: str
    reason: str
    n_bytes: int
    sha256: str | None
    updated_at: str          # ISO 8601 UTC, from the clock

class Ledger:
    def __init__(self, path: str | Path, *, clock: Callable[[], datetime] = <utc now>) -> None
    def close(self) -> None
    def __enter__(self) -> Ledger
    def __exit__(self, *exc: object) -> None          # closes

    def start_run(self, hub: str) -> int
    def finish_run(self, run_id: int) -> None
    def record(self, run_id: int, dataset_id: str, version: str, status: str, *,
               reason: str = "", n_bytes: int = 0, sha256: str | None = None,
               cursor: str | None = None) -> Record
    def get(self, hub: str, dataset_id: str) -> Record | None
    def should_fetch(self, hub: str, dataset_id: str, version: str) -> bool
    def cursor(self, hub: str) -> str | None
    def bytes_downloaded(self, run_id: int) -> int
    def counts(self, hub: str | None = None) -> dict[str, int]
```

### 2.1 Storage
- The file and its parent folder are created if missing. Reopening the same path sees everything committed before.
- Tables (names fixed; columns may be added):
  - `runs(run_id INTEGER PRIMARY KEY AUTOINCREMENT, hub TEXT, started_at TEXT, finished_at TEXT NULL)`;
  - `datasets(hub TEXT, dataset_id TEXT, version TEXT, status TEXT, reason TEXT, n_bytes INTEGER, sha256 TEXT NULL, updated_at TEXT, PRIMARY KEY (hub, dataset_id))`;
  - `events(event_id INTEGER PRIMARY KEY AUTOINCREMENT, run_id INTEGER, hub TEXT, dataset_id TEXT, version TEXT, status TEXT, n_bytes INTEGER, at TEXT)`;
  - `cursors(hub TEXT PRIMARY KEY, cursor TEXT)`.
- Times: `clock()` must return an aware `datetime`; it is stored as `clock().astimezone(UTC).isoformat()`. A naive one raises `ValueError` (v1.1, review round 1).

### 2.2 Runs
- `start_run(hub)`: if `hub` has an open run (no `finished_at`), return its id (resume). Otherwise create a run and return its new id. Ids increase.
- `finish_run(run_id)`: sets `finished_at`. Unknown or already finished run → `ValueError`.

### 2.3 Recording
`record(run_id, dataset_id, version, status, ...)`, for the run's hub:
- Checks, all raising `ValueError` before any write: unknown run; finished run; empty `dataset_id` or `version`; `status` not in `STATUSES`; `n_bytes < 0`; `status` is `skipped` or `failed` with an empty `reason`.
- In **one transaction**: replace the `datasets` row for `(hub, dataset_id)`; append one `events` row; if `cursor` is not `None`, set the hub's cursor. If any write fails, none is kept and the error propagates.
- Returns the stored `Record`.

### 2.4 Reading
- `get`: the record, or `None`.
- `should_fetch(hub, dataset_id, version)`: `True` when there is no record, its version differs, or its status is `failed`. `False` when the same version is `ok` or `skipped`.
- `cursor(hub)`: the last cursor set, or `None`.
- `bytes_downloaded(run_id)`: the sum of `n_bytes` over that run's events (0 for a run with none). Unknown run → `ValueError`.
- `counts(hub=None)`: `{status: number of datasets}` over the latest records, for one hub or all; every status in `STATUSES` is a key, zeros included.

## 3. Guarantees (tested)
1. **Atomic:** a failure inside `record`'s writes leaves the record, the events and the cursor as they were.
2. **Durable:** a second `Ledger` on the same file sees every completed `record`, and an open run resumes with its byte count.
3. **Model:** after any sequence of valid calls, `get`, `should_fetch`, `counts` and `bytes_downloaded` match a plain in-memory model of the rules above.
4. **Metadata only:** no column holds table contents.

## 4. Not here
Downloading, filtering, sketching, the graph (the crawler); deciding what a version string means (the adapter).

## Changelog
- **v1.0 (2026-12-24):** loop 16.
