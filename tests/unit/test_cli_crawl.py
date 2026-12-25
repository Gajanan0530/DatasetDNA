"""The crawl and stats commands: arguments, the dry run and empty stats. No network."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from datasetdna import cli
from tests.integration.crawl_helpers import FakeHub, hub_tables


def test_crawl_needs_hub_and_limit() -> None:
    p = cli.build_parser()
    with pytest.raises(SystemExit):
        p.parse_args(["crawl", "--limit", "5"])
    with pytest.raises(SystemExit):
        p.parse_args(["crawl", "--hub", "kaggle", "--limit", "5"])  # needs written approval
    a = p.parse_args(["crawl", "--hub", "openml", "--limit", "200"])
    assert (a.hub, a.limit, a.max_mb, a.dry_run, a.from_start) == (
        "openml",
        200,
        500.0,
        False,
        False,
    )


def test_bad_limit_is_refused(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit):
        cli.main(["crawl", "--hub", "openml", "--limit", "0"])


def test_dry_run_writes_nothing(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    hub = FakeHub(hub_tables())
    monkeypatch.setattr("datasetdna.crawl.hubs.make_adapter", lambda *a, **k: hub)
    work = tmp_path / "crawl"
    rc = cli.main(
        ["crawl", "--hub", "openml", "--limit", "2", "--dry-run", "--work-dir", str(work)]
    )
    out: dict[str, Any] = json.loads(capsys.readouterr().out)
    assert rc == 0 and out["dry_run"] and out["planned"] == 2 and out["stop_reason"] == "limit"
    assert hub.fetched == [] and not work.exists()


def test_stats_on_an_empty_folder(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert cli.main(["stats", "--work-dir", str(tmp_path)]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out == {"work_dir": str(tmp_path), "feedback": 0}


def test_stats_counts_feedback(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    from datasetdna.api.feedback import FeedbackStore

    work = tmp_path / "crawl"
    work.mkdir()
    FeedbackStore(tmp_path / "feedback.sqlite").record("x:1", "x:2", "wrong", "SIBLING", None)
    assert cli.main(["stats", "--work-dir", str(work)]) == 0
    assert json.loads(capsys.readouterr().out)["feedback"] == 1


def test_no_command_prints_help(capsys: pytest.CaptureFixture[str]) -> None:
    assert cli.main([]) == 0
    assert "crawl" in capsys.readouterr().out


def test_stats_result_leaves_out_the_machine_path(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    saved: dict[str, Any] = {}
    monkeypatch.setattr(
        "datasetdna.results.write_result", lambda name, out, **k: saved.update(name=name, out=out)
    )
    assert cli.main(["stats", "--work-dir", str(tmp_path), "--result", "x"]) == 0
    assert saved == {"name": "x", "out": {"feedback": 0}}
