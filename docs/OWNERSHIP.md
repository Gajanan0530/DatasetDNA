# Ownership

This file is the single source of truth for who writes each source file (Builder Mode, see `docs/MASTER_PROMPT.md`).

- **OWNER**: written by the project owner, by hand. The assistant never creates, edits, formats or commits these files. It writes briefs, contracts and tests for them, and reviews them.
- **ASSISTANT**: written by Claude Code.

Rows in the OWNER table change only when the owner asks in chat. Every OWNER path below has a matching `Edit(...)` deny rule in `.claude/settings.json`; `tests/unit/test_ownership_guardrails.py` fails if the two drift apart.

Status: **approved by the owner on 2026-12-13** (Phase 0 checkpoint).

## OWNER files

| Path | Owner | Phase | Status |
|---|---|---|---|
| `benchmark/mutations.py` | OWNER | 1 | done: written by owner (4986b5b, 544cf8a, 22121b7); review closed after round 3; explain check pass |
| `datasetdna/canonical/types.py` | OWNER | 2 | done: written by owner (4253822, 432ac6b, 2822675); review closed after round 2; explain check pass |
| `datasetdna/canonical/canonicalize.py` | OWNER | 2 | done: written by owner (4253822, 432ac6b, 2822675); review closed after round 2; explain check pass |
| `datasetdna/fingerprint/hashing.py` | OWNER | 2 | done: written by owner (b400ffe, 32cd6a6, 3e0fd75); review closed after round 2; explain check pass. v1.2 subnormal fix by owner (b4dfd5b, 3017501), explain check pass |
| `datasetdna/fingerprint/column_sketch.py` | OWNER | 2 | written by owner (0848af0, 1fcb4bc); review closed after round 2; explain check pass |
| `datasetdna/fingerprint/row_sketch.py` | OWNER | 2 | done: written by owner (baf88ab, 332c96d); review closed after round 2; explain check pass |
| `datasetdna/fingerprint/table_sketch.py` | OWNER | 2 | done: written by owner (baf88ab, 332c96d); review closed after round 2; explain check pass |
| `datasetdna/index/lsh.py` | OWNER | 3 | done: written by owner (3ea2bd1, d9ef81d); review closed after round 2; explain check pass |
| `datasetdna/align/column_matcher.py` | OWNER | 3 | written by owner (91d02db, dae8060); review closed after round 2; explain check pass |
| `datasetdna/align/transforms.py` | OWNER | 3 | written by owner (81e78bb, 18fe2b1); review closed after round 2; explain check pass |
| `datasetdna/features/pair_features.py` | OWNER | 4 | done: written by owner (9687f27, a152139, a380741); review closed after round 2; explain check pass |
| `datasetdna/models/relation.py` | OWNER | 4 | done: written by owner (920595f, 436c8b8, 9088a47, 88c315e); review closed after round 2; explain check pass |
| `datasetdna/models/direction.py` | OWNER | 4 | done: written by owner (76a4fb0, 87a299d); review closed after round 2; explain check pass |
| `datasetdna/models/calibrate.py` | OWNER | 4 | done: written by owner (a480f96, 5f440f1, 214b0ef); review closed after round 2; explain check pass |
| `datasetdna/models/train.py` | OWNER | 4 | done: written by owner (0fc323a, aa1e262); review closed after round 2; explain check pass |
| `eval/metrics.py` | OWNER | 5 | done: written by owner (85dc950, 7e69451, 05f68b1); review closed after round 3; explain check pass |
| `datasetdna/graph/builder.py` | OWNER | 7 | written by owner (95365bf, ad73135); review closed; explain check passed; loop 14 closed |
| `datasetdna/graph/families.py` | OWNER | 7 | written by owner (d49d8bf, 097df1d); review closed; explain check passed; loop 15 closed |
| `datasetdna/crawl/checkpoint.py` | OWNER | 8 | written by owner (c68bbf6, ac06fd7); reviewed, explain check passed, loop closed (owner took it on 2026-12-24, D-068) |

## ASSISTANT files

Everything not listed above, including:

- Scaffold and tooling: `pyproject.toml`, `uv.lock`, `Makefile`, `.pre-commit-config.yaml`, `.github/`, `.gitignore`, `.editorconfig`, `.vscode/`, `configs/`.
- Every package `__init__.py` (created empty in Phase 0; they never re-export OWNER code without the owner's say-so). Decision D-006.
- `datasetdna/config.py`, `datasetdna/logging.py`, `datasetdna/cli.py`.
- `datasetdna/fingerprint/settings.py` (maps the config's design choice to the owner's presets, D-031).
- Later phases: `datasetdna/collectors/`, `datasetdna/index/store.py`, `benchmark/generator.py`, `benchmark/real_families.py`, `eval/run_eval.py`, `eval/baselines/`, experiment and plotting scripts, `datasetdna/api/`, `web/`.
- All tests (the owner may add tests too), `tests/fakes/`, the golden-example generator.
- All docs, except where a doc says otherwise.
- `.claude/settings.json` (changed only when the owner asks).

## Contingency split (agreed in chat, not active)

For `benchmark/mutations.py`, the owner plans to write all of it. If the owner gets stuck, MERGE, NOISE and the hard-negative helpers may move to a separate ASSISTANT file. That happens only when the owner says so, and is then logged below.

## Take-over log

| Date | File | From | To | Reason |
|---|---|---|---|---|
| (none yet) | | | | |
