# Progress

Newest entry first. Each phase entry follows the phase report template in `docs/MASTER_PROMPT.md`.

## Phase 0: foundations and spec lock (2026-12-13), branch `Caesar/phase-0-foundations`

**Status:** built by the assistant. Waiting on the owner checkpoint (taxonomy, hub list, `docs/OWNERSHIP.md`).

**Built (all ASSISTANT)**
- uv project:
  - `pyproject.toml`, `uv.lock`, `.python-version`
  - ruff, mypy (strict), pytest, hypothesis, pytest-cov
  - `.pre-commit-config.yaml`
  - `Makefile`: `test`, `test-owner`, `lint`, `golden` and `clean-data` work. `eval`, `reproduce` and `demo` are stubs that exit 1 on purpose.
  - CI: `.github/workflows/ci.yml`
- `datasetdna/config.py`, `configs/default.yaml`, `datasetdna/logging.py` (JSON lines), `datasetdna/cli.py` (stub).
- An empty package skeleton. No OWNER files exist.
- Golden example: `tests/golden/generate.py` and its tests.
- Builder Mode:
  - `docs/OWNERSHIP.md` (draft)
  - `.claude/settings.json`: 18 deny rules
  - `tests/owner.py`
  - `tests/unit/test_ownership_guardrails.py`
- Docs:
  - `SPEC.md`, `DECISIONS.md` (D-001 to D-009), `RESEARCH_NOTES.md`
  - stubs: `NEGATIVE_RESULTS.md`, `ARCHITECTURE.md`, `CLAIMS.md`
  - an empty `contracts/` folder

**Deny-rule proof:** a Write to `benchmark/mutations.py` was refused with "File is in a directory that is denied by your permission settings", and the file was not created.

**Tests:** see the phase report in chat and the CI run on the branch.

**Open items**
- Research sources on blocked hosts are not verified yet (`docs/RESEARCH_NOTES.md`).
- The hosts will be requested at the start of Phase 1 (D-003).

## Explain-check log

| Module | Date | Result |
|---|---|---|
| (none yet) | | |
