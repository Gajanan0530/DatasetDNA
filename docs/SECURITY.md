# Security and privacy

This page covers what DatasetDNA protects, how it does it, and what is still missing before it can face the public internet. The audit's numbers are in `results/phase11_security_audit.json`. The defaults below are decision D-077.

## What we protect

1. **The contents of tables.** Only salted hashes, sketches and metadata are stored. Evidence shows column names and aggregate statistics, never cell values.
2. **A user's uploaded table.** It is sketched and deleted. Nothing about it is kept, apart from an optional rating, if the user leaves one.
3. **The machine that runs the server.** No uploaded byte can run code, and the server only fetches http(s) URLs.

## How

| Risk | Control | Checked by |
|---|---|---|
| Cell values reach storage or a response | Sketches only; evidence names columns and aggregates; raw files deleted in `finally` | `tests/api/test_privacy.py` (sentinel values), `eval/privacy_audit.py` on the crawl index |
| A raw file is left on disk | Deleted in `finally`; stale upload folders cleared at start; the privacy audit counts any data file left in the index folder | `tests/unit/test_privacy_audit.py`, `eval/privacy_audit.py` |
| An upload runs code | The type is decided by the file's bytes: Parquet (`PAR1`) or UTF-8 text only. Pickle, Excel, zip and gzip are refused. The size cap is 50 MB, and there are row and column caps | `tests/api/test_upload.py` |
| A malformed sketch | Strict schema, a version field, an 8 MB cap | `tests/api/test_upload.py` |
| The model file runs code | The bundle is a pickle, so it is loaded only from the local cache, and only if its sha256 is the pinned one (D-048). A bundle with a wrong hash means "no model", not a crash | `tests/unit/test_serve_runtime.py` |
| A URL opens a local file | `HttpClient` and `datasetdna lookup --api` refuse every scheme except http and https | `tests/unit/test_openml_source.py` |
| Downloads run away | A byte budget per crawl; for `make reproduce`, one ledger that every process shares, with a hard stop | `tests/unit/test_openml_source.py` |
| Lookups use up the CPU | At most 10 `POST /api/lookup` calls a minute per client address (HTTP 429 after that) | `tests/api/test_hardening.py` |
| Feedback spam | The same pair cannot be rated twice within 10 seconds | `tests/api/test_map_feedback.py` |
| Data or secrets in git | No data file is tracked, no file is over 5 MB, and a pattern scan of all history finds no secrets | `eval/phase11_security_audit.py` |
| Vulnerable dependencies | pip-audit and npm audit, in CI on every push | CI `audit` job |

## Deployment defaults (D-077)

1. **Salt.** The salt in `configs/default.yaml` is public and is meant for local use only. A deployment sets its own salt with `DATASETDNA_INDEX_SALT`. Changing the salt makes every stored sketch unusable, so the index must be rebuilt. Uploaded sketches must be made with the same salt as the index.
2. **No accounts; local by default.** `datasetdna serve` binds to 127.0.0.1. The Docker port is published on 127.0.0.1 only. For public use, put a reverse proxy in front that handles TLS and authentication. The proxy must also pass the real client address, or every user shares one rate-limit budget.
3. **Rate limit.** 10 lookups a minute per client address. The limit lives in memory, in one process, so with several server workers each worker counts on its own.

## The Docker image

- It runs as a non-root user (uid 10001), on a read-only root filesystem, with every Linux capability dropped and `no-new-privileges` set.
- It holds no data. The index, bundle and feedback live in the `data/cache` volume.
- It serves with waitress, not Flask's development server. Its health check calls `/api/health`.

## Accepted risks

| Item | Why it is accepted | Review |
|---|---|---|
| CVE-2026-137940 (pillow, `ImageMath`) | pillow is a dev-only dependency, used by matplotlib for figures. It is not in the server install or the image, and `ImageMath` is never called. No fixed release was out on 2026-12-25 | Upgrade when a fix is released |
| Code findings from ruff's security rules | Listed in the audit result. The calls to `subprocess` run `git` with fixed arguments; `random` is used for sampling, not secrets; the remaining `assert`s narrow types. Two findings are in OWNER files and are reported to the owner, not changed | Owner decides on their two |

## Still missing for a public deployment

- Authentication and TLS (the reverse proxy's job).
- A shared rate limit across workers, for example in Redis.
- Monitoring and log shipping.
- A takedown process for hub tables whose licence changes.
