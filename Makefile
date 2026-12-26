.PHONY: install test test-cov test-owner lint format-check eval eval-write reproduce demo clean-data golden web web-test e2e screenshots trace ai-usage release demo-data demo-build

install:
	uv sync

test:
	uv run pytest --cov --cov-report=term-missing

# Full suite with branch coverage, stored as results/phase11_coverage.json (D-077).
test-cov:
	uv run pytest --cov --cov-report=term --cov-report=json:.coverage.json; \
	code=$$?; uv run python -m eval.phase11_coverage .coverage.json --exit-code $$code; exit $$code

# Runs contract tests for OWNER modules strictly: a missing module is a failure, not a skip.
test-owner:
	DATASETDNA_STRICT_OWNER=1 uv run pytest -m owner_pending

lint:
	uv run ruff check .
	uv run ruff format --check .
	uv run mypy datasetdna benchmark eval tests

golden:
	uv run python -m tests.golden.generate --check

# Reruns the evaluation into a scratch folder and checks every committed result and
# figure is reproduced. Writes nothing. The single test run is only re-checked (D-049).
eval:
	uv run python -m eval.reproduce_eval

# Rewrites the result files and figures (commit first: the stamp records the commit).
eval-write:
	uv run python -m eval.phase4_validation --no-wandb
	uv run python -m eval.phase5_simclone
	uv run python -m eval.phase5_test_run --rerun-identical
	uv run python -m eval.phase5_errors
	uv run python -m eval.phase5_figures

# Rebuild every result from a fresh clone and compare with git (D-076). Downloads up to
# 2.2 GB (hard stop); resumable. Measure first with: uv run python -m eval.reproduce_all --plan-only
reproduce:
	uv run python -m eval.reproduce_all

# The UI (web/, Phase 10): build it, unit tests and lint, Playwright with axe.
web:
	cd web && npm ci && npm run build

web-test:
	cd web && npm run lint && npm test

e2e: web
	cd web && npx playwright test

# Screenshots for review: needs `datasetdna serve` on the crawl index and the frozen bundle.
screenshots: web
	cd web && npm run screenshots

# The API and UI on http://127.0.0.1:8000 with the golden example (needs the frozen bundle).
demo: web
	uv run python -m tests.e2e.golden_server --port 8000

# Wipes the gitignored local cache of public base tables (DECISIONS D-004).
clean-data:
	rm -rf data/cache

# Phase 12 (D-081): every measured number in the release docs traces to results/.
trace:
	uv run python -m eval.trace_numbers

# Regenerates AI_USAGE.md from docs/OWNERSHIP.md and git history.
ai-usage:
	uv run python -m eval.ai_usage

# Builds the benchmark release package (hashes and sketches only) from the local caches.
release:
	uv run python -m eval.build_release

# The read-only demo on GitHub Pages (D-086): export the API's answers over the crawl
# index, then build the static site into web/dist.
demo-data:
	uv run python -m eval.export_demo

demo-build:
	cd web && VITE_DEMO=1 npm run build
