# DatasetDNA

Reconstructs the lineage (family tree) of public tabular datasets from their contents: relationship type, direction, calibrated confidence and evidence for each link. Full spec: `docs/MASTER_PROMPT.md`. Progress: `docs/PROGRESS.md`. Decisions: `docs/DECISIONS.md`.

## Read first
1. `docs/MASTER_PROMPT.md`
2. `docs/OWNERSHIP.md` (who writes which file)
3. `docs/PROGRESS.md`
4. `docs/DECISIONS.md`

## Builder Mode is ON
The owner writes the files marked OWNER in `docs/OWNERSHIP.md`. You mentor, write tests and contracts, and review.
- Never create, edit, format or auto-fix an OWNER file. Not even a typo. Suggest the change in chat. Run linters in check mode only.
- Never stage or commit OWNER files. Never use the shell to get around the deny rules in `.claude/settings.json`.
- Per OWNER module: plain-words brief, then `docs/contracts/<module>.md` and failing tests, then the owner implements, then review (numbered findings, no rewritten code), then 3 explain-check questions.
- Hint ladder when the owner is stuck: idea, then steps, then one snippet of at most 5 lines. Never a whole function.
- If the owner says "take over <file>", log the move in `docs/OWNERSHIP.md` and do it.
- `AI_USAGE.md` and `docs/CLAIMS.md` state the real split. Never word a document so it misstates who wrote what.
- Explain in plain words, short sentences, one idea at a time.

## Commands
- `make test` runs the full test suite.
- `make lint` runs ruff and mypy.
- `make eval` runs the evaluation harness.
- `make reproduce` regenerates all results from a fresh clone.
- `make demo` starts the API and UI with the golden example.

## Rules (short version)
- Never state a number that is not in a committed file under `results/`. Write "not yet measured" instead.
- Split by base dataset or family, never by pair. Never tune on the frozen test set.
- Store only salted hashes, sketches and metadata. Delete raw files right after fingerprinting. Never commit data.
- Evidence shown to users has column names and aggregate stats only, never raw cell values.
- No network in tests. Use recorded fixtures. Fix seeds everywhere.
- Respect hub terms, licenses and rate limits. Kaggle only after the owner approves in writing.
- Ask the owner before adding paid services, keys, large downloads (over 1 GB), changing the taxonomy or leaving the spec.

## Workflow
1. Plan mode first. Wait for approval.
2. Tests first where feasible.
3. Run tests and linters. Show the output before saying something works.
4. Update `docs/PROGRESS.md` and `docs/DECISIONS.md`.
5. Commit with a conventional commit message, one branch per milestone.
6. Send the phase report, then wait for "approved, start phase N".
7. Run `/clear` between phases and re-read the files above.

## Conventions
- Python 3.12, `uv`, type hints everywhere, ruff-formatted.
- Flask 3 with Pydantic v2 schemas for the API.
- Frontend: Vite, React, TypeScript, Cytoscape.js.
- Log failures and weak results in `docs/NEGATIVE_RESULTS.md`.
