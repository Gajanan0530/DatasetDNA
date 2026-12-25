from __future__ import annotations

from eval import phase11_coverage as pc


def test_summarize_groups_by_package() -> None:
    f = {"num_statements": 10, "covered_lines": 8, "num_branches": 4, "covered_branches": 2}
    report = {
        "files": {
            "datasetdna/api/app.py": {"summary": f},
            "datasetdna/cli.py": {"summary": f},
            "eval/x.py": {"summary": f},
        },
        "totals": {
            "percent_covered": 71.4,
            "num_statements": 30,
            "covered_lines": 24,
            "num_branches": 12,
            "covered_branches": 6,
        },
    }
    out = pc.summarize(report)
    assert set(out["by_package"]) == {"datasetdna/api", "datasetdna", "eval"}
    assert out["line_percent"] == 80.0 and out["branch_percent"] == 50.0
    assert out["by_package"]["eval"]["files"] == 1
