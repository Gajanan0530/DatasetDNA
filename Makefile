.PHONY: install test test-owner lint format-check eval reproduce demo clean-data golden

install:
	uv sync

test:
	uv run pytest --cov --cov-report=term-missing

# Runs contract tests for OWNER modules strictly: a missing module is a failure, not a skip.
test-owner:
	DATASETDNA_STRICT_OWNER=1 uv run pytest -m owner_pending

lint:
	uv run ruff check .
	uv run ruff format --check .
	uv run mypy datasetdna benchmark eval tests

golden:
	uv run python -m tests.golden.generate --check

eval:
	@echo "make eval: not yet implemented (Phase 5)"; exit 1

reproduce:
	@echo "make reproduce: not yet implemented (Phase 11)"; exit 1

demo:
	@echo "make demo: not yet implemented (Phase 9/10)"; exit 1

# Wipes the gitignored local cache of public base tables (DECISIONS D-004).
clean-data:
	rm -rf data/cache
