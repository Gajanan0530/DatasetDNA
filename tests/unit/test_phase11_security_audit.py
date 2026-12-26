"""The security audit's pure checks. No network."""

from __future__ import annotations

from pathlib import Path

from eval import phase11_security_audit as sa

FAKE = {
    "aws": "key = AKIA" + "ABCDEFGHIJKLMNOP",
    "gh": "token ghp_" + "a" * 36,
    "pem": "-----BEGIN RSA " + "PRIVATE KEY-----",
    "assigned": 'API_KEY = "' + "Zx9" * 8 + '"',
}


def test_secret_patterns_find_known_shapes() -> None:
    hits = sa.scan_lines(list(FAKE.values()))
    assert hits["aws_access_key"] == 1
    assert hits["github_token"] == 1
    assert hits["private_key"] == 1
    assert hits["assigned_secret"] >= 1


def test_ordinary_code_is_not_a_secret() -> None:
    lines = [
        'index_salt: str = "datasetdna-v1-salt"',
        "token = request.headers.get('x')",
        "password_hint = None",
        'FROZEN_BUNDLE_SHA = "c8cf8b702927ad64123c90dfbdc614b9f917f193607d7665c2bec38fd71e5a02"',
    ]
    assert not sa.scan_lines(lines)


def test_data_files_are_refused_unless_fixtures() -> None:
    out = sa.tracked_data(["a/b.parquet", "tests/fixtures/tiny.csv", "x.py", "d/e.SQLITE"])
    assert out["data_files"] == ["a/b.parquet", "d/e.SQLITE"]
    assert out["allowed_fixtures"] == 1 and out["pass"] is False


def test_owner_files_without_an_ownership_table(tmp_path: Path) -> None:
    owners = sa.owner_files(tmp_path / "missing.md")
    assert "datasetdna/models/train.py" in owners
    assert "eval/phase11_security_audit.py" not in owners
    assert len(owners) == 19


def test_owner_files_read_an_ownership_table_when_there_is_one(tmp_path: Path) -> None:
    table = tmp_path / "OWNERSHIP.md"
    table.write_text("| `a/b.py` | OWNER | x |\n| `c.py` | ASSISTANT | y |\n", encoding="utf-8")
    assert sa.owner_files(table) == {"a/b.py"}
