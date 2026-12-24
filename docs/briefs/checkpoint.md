# Brief: the crawl ledger (`datasetdna/crawl/checkpoint.py`)

Phase 8, module loop 16. Owner writes the file. Contract: `docs/contracts/checkpoint.md`. Used by `datasetdna/crawl/crawler.py` (assistant).

## What it does, in plain words
The crawler visits thousands of datasets on a hub, one at a time. It can stop halfway: a crash, a lost connection, a laptop lid closed. The ledger is its memory. It answers four questions:
1. **Have I seen this dataset, in this version?** If yes, and it went fine or was rightly skipped, don't download it again. If it's new, failed last time, or changed on the hub, fetch it. That one rule gives both *resume* and *incremental updates*.
2. **Where was I in the hub's list?** A cursor per hub, so a restart picks up where it stopped.
3. **How much have I downloaded in this run?** The owner capped the first crawl at 500 MB. The ledger adds up the bytes, so a crash doesn't reset the count.
4. **What happened overall?** Counts per status, for `datasetdna stats`.

It stores metadata only: ids, versions, statuses, reasons, byte counts and a file hash. Never a cell value.

## Everyday analogy
A library's returns book. Every book (dataset) has one line: which edition, and whether it was shelved, refused, or damaged in transit. A bookmark (cursor) marks how far down the delivery list you got. A tally at the bottom of each day's page (run) counts how much weight came in. If the librarian goes home mid-shift, the next one reads the book and carries on.

## Terms, one line each
- **Run:** one crawl of one hub, from start to finish. A crashed run stays open, and the next start continues it.
- **Record:** the latest state of one dataset: version, status, reason, bytes, hash, time.
- **Event:** one line appended per `record` call. Records are overwritten, events never are. The byte budget sums events, so re-fetching a changed dataset still counts.
- **Cursor:** an opaque text the adapter understands, such as an offset into OpenML's list.
- **Transaction:** a group of writes that all happen or none do.

## The one hard rule: one call, one transaction
`record(...)` writes a dataset's record, an event and (optionally) the cursor. If the process dies in the middle, either all three are saved or none is. Otherwise the cursor could move past a dataset whose record never landed, and resume would skip it forever. SQLite gives this for free if all three writes share one transaction (`with conn:` or `BEGIN` ... `COMMIT`).

## Design choices (fixed by the contract; tell me if you disagree)
- **SQLite** in one file, like `SketchStore` and `GraphStore`. Fixed table names, so the crawler's privacy audit can scan them.
- **A failed dataset is retried; a skipped one is not** (unless its version changes). A skip is a decision (too big, wrong licence); a failure is bad luck (timeout, broken file).
- **Times come from an injected clock**, so tests are repeatable.

## What can go wrong (and what the tests check)
- A cursor that advances without its record (the transaction rule; a test forces a failure halfway through).
- Bytes lost on re-download (events, not records, are summed).
- Resuming a finished run, or recording into it.
- Bad input: unknown status, negative bytes, a skip or failure with no reason, empty ids.

## Explain-check topics (after the review)
1. Why must the record, the event and the cursor be one transaction? Describe the exact bug if the cursor were saved first and the process died before the record.
2. Why is a `failed` dataset fetched again but a `skipped` one not? Give one reason each could be wrong.
3. Why does the budget sum events, not records?
