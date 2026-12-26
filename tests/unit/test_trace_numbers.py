"""Tests for the number tracer (eval/trace_numbers.py), the Phase 12 exit gate (D-081)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from eval import trace_numbers as tn


@pytest.fixture
def repo(tmp_path: Path) -> Path:
    (tmp_path / "results").mkdir()
    body = {"provenance": {"seed": 1}, "result": {"f1": 0.8333, "n": 1650, "bytes": 1651641032}}
    (tmp_path / "results" / "r.json").write_text(json.dumps(body), encoding="utf-8")
    return tmp_path


def check(repo: Path, text: str) -> list[tn.Untraced]:
    doc = repo / "DOC.md"
    doc.write_text(text, encoding="utf-8")
    return tn.untraced(doc, repo)


def test_a_linked_number_found_in_its_file_is_traced(repo: Path) -> None:
    assert check(repo, "F1 is 0.8333 on 1,650 pairs ([r](results/r.json)).\n") == []


def test_a_number_without_a_link_is_untraced(repo: Path) -> None:
    out = check(repo, "F1 is 0.8333.\n")
    assert [(u.number, u.reason) for u in out] == [("0.8333", "no results link")]


def test_a_number_not_in_the_linked_file_is_untraced(repo: Path) -> None:
    out = check(repo, "F1 is 0.91 (results/r.json).\n")
    assert [(u.number, u.reason) for u in out] == [("0.91", "not in results/r.json")]


def test_rounding_needs_a_marker(repo: Path) -> None:
    assert check(repo, "F1 0.83 (results/r.json).\n")[0].number == "0.83"
    assert check(repo, "F1 0.83, rounded (results/r.json).\n") == []


def test_percent_matches_a_share(repo: Path) -> None:
    assert check(repo, "F1 83.33% (results/r.json).\n") == []


def test_each_table_row_needs_its_own_link(repo: Path) -> None:
    text = "| m | v |\n|---|---|\n| f1 | 0.8333 [r](results/r.json) |\n| n | 1650 |\n"
    out = check(repo, text)
    assert [(u.number, u.line) for u in out] == [("1650", 4)]


def test_a_missing_results_file_is_untraced(repo: Path) -> None:
    assert check(repo, "F1 0.8333 (results/gone.json).\n")[0].reason == "missing results/gone.json"


def test_exempt_forms_are_not_measurements(repo: Path) -> None:
    text = (
        "Phase 12 of 13 phases, D-038, v1.0, on 2026-12-26, Python 3.12, recall@10, p95, "
        "`make test 2`, commit c8cf8b70, [link](https://example.org/1234) and "
        "`results/r.json`.\n"
    )
    assert check(repo, text) == []


def test_fenced_code_is_skipped(repo: Path) -> None:
    assert check(repo, "```bash\nuv run x --port 8000\n```\n") == []


def test_the_release_docs_trace() -> None:
    """The exit gate: README and WRITEUP hold no untraced number."""
    out = [u for d in tn.DOCS for u in tn.untraced(tn.REPO_ROOT / d, tn.REPO_ROOT)]
    assert out == [], "\n".join(str(u) for u in out)


def test_list_markers_and_addresses_are_not_measurements(repo: Path) -> None:
    assert check(repo, "1. Fetch tables.\n2. Serve on 127.0.0.1:8000.\n") == []


def test_a_row_index_is_not_a_measurement(repo: Path) -> None:
    assert check(repo, "| 7 | a claim | [r](results/r.json) |\n") == []
    assert check(repo, "| 7 | F1 0.8333 | [r](results/r.json) |\n") == []
    assert check(repo, "| 7 | F1 0.91 | [r](results/r.json) |\n")[0].number == "0.91"


def test_numbered_headings_and_section_references_are_labels(repo: Path) -> None:
    assert check(repo, "## 5.1 Results\n\nAs Section 5.3 shows.\n") == []


def test_written_dates_are_labels(repo: Path) -> None:
    assert check(repo, "26 Dec 2026 · a byline\n\nOn 3 March 2025 it ran.\n") == []
