# Architecture

DatasetDNA reads public tables, keeps only salted sketches of them, and works out which tables were derived from which. This page explains how the code is laid out and how data moves through it. The taxonomy and the phase plan are in `docs/SPEC.md`. Decisions are in `docs/DECISIONS.md`, and numbers are only in `results/`.

## The data flow

```
hub (OpenML, UCI, PMLB)
  -> collectors / crawl     fetch one file, check size and licence
  -> canonical              one canonical form per table (types, order, NaN)
  -> fingerprint            salted MinHash, column sketches, row sketch
  -> raw file deleted       right after sketching, in a finally block
  -> index (SQLite)         sketches and metadata only
  -> LSH candidates         top-K suspects per table
  -> align                  match columns, detect transforms
  -> features               one feature row per candidate pair
  -> models                 edge type, labels, direction, calibrated
  -> graph                  a DAG of PARENT_OF edges, plus families
  -> API (Flask) -> web UI (React, Cytoscape)
```

Evaluation (`eval/`) and the synthetic benchmark (`benchmark/`) sit beside this flow. They use the same code.

## The ten layers

| # | Layer | Package | What it does |
|---|---|---|---|
| 1 | Collectors | `datasetdna/collectors/`, `datasetdna/crawl/`, `benchmark/openml_source.py` | Hub listings, polite HTTP (rate limit, backoff, http(s) only, a byte budget), a resumable crawl with a ledger |
| 2 | Canonicalizer | `datasetdna/canonical/` | One canonical form per table, so a reordered copy sketches the same |
| 3 | Fingerprints | `datasetdna/fingerprint/` | Salted value hashing, column sketches, row sketches, the table sketch |
| 4 | LSH candidate search | `datasetdna/index/` | `lsh.py` finds top-K suspects; `store.py` keeps sketches in SQLite |
| 5 | Column aligner | `datasetdna/align/` | Matches columns by sketch, and names the transform (scale, round, recode...) |
| 6 | Pair features and evidence | `datasetdna/features/`, `datasetdna/models/evidence.py` | Feature rows for a pair; evidence as column names and aggregates only |
| 7 | Calibrated models | `datasetdna/models/` | XGBoost edge and label models, a direction model, Platt calibration, an abstain threshold |
| 8 | Graph builder | `datasetdna/graph/` | A DAG from scored edges, families, SQLite storage with build numbers |
| 9 | API and web UI | `datasetdna/api/`, `web/` | Flask 3 with Pydantic v2 schemas and an OpenAPI file; React, Vite, Cytoscape |
| 10 | Evaluation and tracking | `eval/`, `benchmark/`, `results/` | The benchmark, metrics, baselines, the frozen test run, reproduction |

## Where data lives

| Store | Path (gitignored unless noted) | May hold |
|---|---|---|
| Base-table cache | `data/cache/openml/`, `data/cache/uci/` | Pinned public tables, for experiments only (D-004); each checked by sha256 |
| Crawl index | `data/cache/crawl/sketches.sqlite` | Salted sketches and metadata (name, hub, licence, size, dates) |
| Graph | `data/cache/crawl/graph.sqlite` | Edges, scores, families, build numbers |
| Crawl ledger | `data/cache/crawl/ledger.sqlite` | What was fetched, its bytes and sha256, why a table was skipped |
| Feedback | `data/cache/feedback.sqlite` | Right, wrong or unsure per pair, and what was shown |
| Model bundle | `data/cache/models/phase4_bundle.pkl` | The frozen Phase 4 model, loaded only if its sha256 is the pinned one (D-048) |
| Registries (committed) | `benchmark/*.yaml` | Metadata and sha256 pins, never data |
| Results (committed) | `results/` | Aggregates, each stamped with the git SHA and seed |

Raw files are deleted right after sketching. No raw cell value is written to the index, the graph, the API or the UI. `eval/privacy_audit.py` and `tests/api/test_privacy.py` check this.

## Running it

- **Local development:** `datasetdna serve` uses Flask's development server on 127.0.0.1.
- **Docker:** `docker compose up --build` uses waitress (`serve --production`) as a non-root user, on a read-only filesystem, with `data/cache` as a volume. The port is published on 127.0.0.1 only. The image holds no data.
- **Public use** needs a reverse proxy with authentication in front (`docs/SECURITY.md`).

## Reproduction

- `make eval` reruns Phases 4 and 5 from the local caches and compares them with the committed results.
- `make reproduce` starts from a fresh clone. It downloads the pinned tables (a hard stop at 2.2 GB in total, shared by every process), rebuilds Phases 1 to 7 in resumable stages, and compares every tracked file with git. The Phase 8 crawl results are a snapshot of a live hub, so they are listed as not reproduced (D-076).

## Who wrote what

Builder Mode (`docs/OWNERSHIP.md`) splits the code:
- **The owner wrote by hand** the core algorithms: canonicalization, the four sketch modules, LSH, the column matcher and transform detector, pair features, the relation, direction, calibration and training modules, the evaluation metrics, the graph builder and families, the crawl checkpoint, and the benchmark mutations.
- **The assistant wrote** everything around them: the collectors and crawler, the SQLite stores, the API, the web UI, the experiment scripts, the tests, the tooling and the docs.

The table in `docs/OWNERSHIP.md` lists every file and is the source of truth.

## Extension points

- **A new hub:** an adapter in `datasetdna/crawl/hubs.py` that lists tables and downloads one file through `HttpClient`.
- **A new feature:** this is an owner module (`features/pair_features.py`). After a change, retrain and freeze a new bundle with a new decision. The old test split may not be scored again.
- **A new API route:** add it to `ROUTES` in `datasetdna/api/openapi.py`. The contract tests check that every route is documented.

## Known limits

- Tables made mostly of low-cardinality columns are hard to find by search (`docs/NEGATIVE_RESULTS.md`).
- The model leans on column names. Shared schemas, such as the NASA defect sets, can fool it.
- The rate limit and feedback store run in memory and SQLite on one process. They are not built for many server workers.
