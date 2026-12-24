# The DatasetDNA API

A Flask 3 JSON API over the lineage index. Code: `datasetdna/api/`. Decisions: D-072. The machine-readable contract is `GET /api/openapi.json` (OpenAPI 3.1, built from the Pydantic models in `datasetdna/api/schemas.py`); `GET /api/docs` lists the operations on a plain page.

## Run it
```bash
uv run datasetdna serve --port 8000
```
- Serves the crawl index in `data/cache/crawl/` (or `--work-dir`, or the `DATASETDNA_INDEX` environment variable). The index is reread when its files change, so a finished crawl shows up without a restart.
- Loads the frozen Phase 4 model, checked by hash (D-048). Without it, every endpoint works except `POST /api/lookup`, which answers 503.
- This is Flask's development server, bound to 127.0.0.1. A public deployment (a WSGI server, auth, rate limits) is Phase 11 work.

## Endpoints
| Method and path | Answer |
|---|---|
| `GET /api/health` | status, tables in the index, graph build, whether the model is loaded |
| `GET /api/stats` | tables per hub, pairs scored, related pairs, parent links, families |
| `GET /api/datasets?q=&limit=` | tables whose id or name contains `q` (limit at most 200) |
| `GET /api/datasets/{id}` | one table's metadata and its family id |
| `GET /api/datasets/{id}/relatives` | parents, children, siblings, related (direction unknown), and how many compared tables were judged unrelated |
| `GET /api/edges/{a}/{b}` | the verdict on a pair: type, probabilities, the kept direction and its source, a plain "why this direction" sentence, evidence sentences, and the column mapping (column names, match scores, transform kind) |
| `GET /api/families/{id}` | members, roots, parent links, related links and siblings, as the Phase 10 tree draws them |
| `POST /api/lookup` | where your table would sit (below) |

Errors always look like `{"code": "...", "message": "..."}`: 400 `bad_request` or `bad_upload`, 404 `not_found`, 405, 413 `too_large`, 503 `no_model`, 500 `internal`. No message carries a stack trace, a file path or a cell value.

## Looking up your own table
**Path 1, recommended: fingerprint on your machine.** Your data never leaves it; only the sketch is sent.
```bash
uv run datasetdna fingerprint my.csv -o my.sketch.json
uv run datasetdna lookup my.sketch.json --api http://127.0.0.1:8000
```
Without `--api`, `lookup` runs against this machine's index directly. The sketch file is `{"format_version": 1, "sketch": {...}}`; the server checks its format and that it was made with the index's fingerprint settings.

**Path 2: send the file.** `POST /api/lookup` with a multipart field `file`: CSV, TSV or Parquet, at most 50 MB.
- The format is decided from the bytes, not the name: Parquet starts with `PAR1`; anything else must be UTF-8 text with a comma, tab, semicolon or pipe separator. Pickle, Excel, zip and gzip are refused, so no uploaded byte is ever executed.
- The file is written to a private temporary folder under the index's `tmp/`, read, sketched and deleted in the same request, also when anything fails. Folders a killed server left behind are deleted when the server starts.
- The file name is never stored, logged or echoed back.

**What a lookup does:** it finds the upload's candidates in the index, scores the upload against each with the frozen model, rebuilds a small graph (the upload, its candidates and the verdicts among them) with the owner's `build_dag` and `build_families`, and returns the upload's relatives, the verdicts with evidence and column mapping, and how many tables were checked. **Nothing is kept** (D-072): no sketch, no file, and the log line holds only the path used and the number of candidates.

## Privacy
- Responses hold ids, names, sizes, dates, licences, probabilities, change labels, evidence sentences built from aggregate statistics, and column names. Never a cell value, never a sketch hash.
- `tests/api/test_privacy.py` calls every endpoint on an index whose tables carry sentinel strings, and checks that no text cell value, no row-level tuple (two cell values from one row) and no sketch hash appears in any response.
- **The salt is public.** `index_salt` is in the committed config, and local fingerprinting needs it, so anyone can make sketches that match the index. Low-cardinality columns are not indexed for this reason (D-060, follow-up 1). A public deployment could use its own salt; that is a Phase 11 decision.

## Known limits
- Lookups run the model on the server: seconds for small tables, longer for wide ones. The 50 MB cap bounds a file upload; the local path moves sketching to the user's machine.
- The API reports the model faithfully, including its known errors: in the Phase 8 index, generated BNG tables are shown as parents of their originals (NEGATIVE_RESULTS, Phase 8).
