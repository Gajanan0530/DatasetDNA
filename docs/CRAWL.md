# Crawling hubs

How DatasetDNA indexes public tables from OpenML, UCI and PMLB, and how to run it on a schedule. Decisions: D-068, D-069. Code: `datasetdna/crawl/`, the owner's ledger `datasetdna/crawl/checkpoint.py`.

## Run it
```bash
uv run datasetdna crawl --hub openml --limit 200 --max-mb 500 --dry-run
uv run datasetdna crawl --hub openml --limit 200 --max-mb 500
uv run datasetdna stats
uv run python -m eval.privacy_audit
```
- `--dry-run` lists and filters, and asks each hub for licence and file size. It downloads no data and writes nothing; a dry run before every new volume is the rule.
- `--limit` caps the tables downloaded in one run; `--max-mb` caps the bytes downloaded in one run (default 500); `--max-file-mb` caps one file (default 200).
- `--from-start` ignores the saved cursor. Rarely needed: every run already makes one lap (below).
- `--result <name>` also writes `results/<name>.json` with the run's summary.
- Volume rule: more than 1 GB in total, or a new hub's first crawl, needs the owner's approval first (spec rule 7, D-068). Kaggle and Hugging Face are not crawled.

## What a run does
1. Lists the hub from the ledger's saved cursor to the end, then from the start back to it ("one lap", D-069).
2. Skips a dataset when the listing shows it is too small or too large (`configs/default.yaml` size caps), or when the ledger has this version as `ok` or `skipped`. Failed datasets are retried.
3. Asks the hub for the licence, file URL and size, and filters again. OpenML is indexed whatever its licence field, with a `publishable` flag (D-018, D-069); UCI needs CC BY 4.0 or CC0; PMLB needs a publishable OpenML source (D-068).
4. Stops before a download that would pass the run's byte budget.
5. Downloads into `data/cache/crawl/tmp/`, reads the table, checks its real shape, fingerprints it, stores the sketch and metadata, and deletes the raw file in the same step, also when anything fails.
6. After the pass, scores the candidate pairs not scored yet with the frozen model, rebuilds the graph (the owner's `build_dag` and `build_families`) and saves it as a new build.
7. Scans every file in the folder for the text cell values it saw (held in memory only) and writes `last_crawl.json`.

## Where things live (all gitignored)
`data/cache/crawl/`: `sketches.sqlite` (sketches and metadata), `graph.sqlite` (verdicts and graph builds), `ledger.sqlite` (the owner's crawl ledger), `crawl.log` (JSON lines), `last_crawl.json`. This index is separate from the benchmark and Phase 6 stores, and nothing measured on it is used for tuning.

## Being a polite client
- One request per 0.5 s at most, with exponential backoff on 429 and 5xx (`benchmark/openml_source.py`).
- A generic user agent; no account, key or personal detail is sent.
- Official APIs and file hosts only: the OpenML API and `data.openml.org`, the UCI API and `archive.ics.uci.edu`, PMLB's files on GitHub.

## A crash, a limit, a changed dataset
- **Crash or Ctrl-C:** the run stays open in the ledger. The next `crawl` resumes it: same run, same byte count, starting at the saved cursor. Finished datasets are not downloaded again.
- **Limit or budget reached:** the run finishes. The next `crawl` is a new run with a fresh budget and continues from the cursor.
- **A dataset changes on the hub:** its version differs from the ledger's, so the lap downloads it again, replaces its sketch, deletes its old verdicts and rescores it.

## The scheduled run (documented, not switched on)
A weekly incremental crawl, once the owner approves the weekly volume:
```cron
# m h dom mon dow  command (Mondays 03:17 UTC; limits per hub)
17 3 * * 1  cd /srv/datasetdna && uv run datasetdna crawl --hub openml --limit 100 --max-mb 300 >> data/cache/crawl/cron.log 2>&1 && uv run python -m eval.privacy_audit >> data/cache/crawl/cron.log 2>&1
```
- Each week costs listing requests plus the new and changed datasets, within its own budget.
- A failed audit exits with an error, so the cron log shows it; the next run does not start until someone looks.
- On CI it would need a persistent volume for `data/cache/crawl/`; a fresh runner would recrawl from scratch. That is why it is a server cron job, not a CI job.
