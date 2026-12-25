"""The fingerprint, lookup and serve commands. No network: lookup runs in-process."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from datasetdna import cli
from datasetdna.api import schemas as s
from tests.api.conftest import build_index
from tests.integration.crawl_helpers import FakeScorer, hub_tables


def test_fingerprint_writes_only_a_sketch(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    src = tmp_path / "mine.csv"
    hub_tables()["b"].to_csv(src, index=False)
    out = tmp_path / "mine.sketch.json"
    assert cli.main(["fingerprint", str(src), "-o", str(out)]) == 0
    body = json.loads(out.read_text("utf-8"))
    assert body["format_version"] == 1 and body["sketch"]["n_rows"] == 200
    assert "SENTINEL" not in out.read_text("utf-8")  # no cell value in the sketch
    printed = json.loads(capsys.readouterr().out)
    assert printed["n_cols"] == hub_tables()["b"].shape[1]


def test_lookup_in_process(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    build_index(tmp_path / "idx")
    src = tmp_path / "mine.parquet"
    hub_tables()["b"].to_parquet(src, index=False)
    sketch = tmp_path / "mine.sketch.json"
    cli.main(["fingerprint", str(src), "-o", str(sketch)])
    capsys.readouterr()
    monkeypatch.setattr(cli, "frozen_scorer", lambda: FakeScorer())
    assert cli.main(["lookup", str(sketch), "--work-dir", str(tmp_path / "idx")]) == 0
    out: dict[str, Any] = json.loads(capsys.readouterr().out)
    assert s.LookupOut.model_validate(out).source == "sketch"


def test_serve_parser() -> None:
    a = cli.build_parser().parse_args(["serve", "--port", "9000"])
    assert (a.command, a.host, a.port) == ("serve", "127.0.0.1", 9000)


def test_serve_production_uses_waitress(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    import waitress

    from datasetdna.api import app as app_mod

    seen: dict[str, object] = {}
    monkeypatch.setattr(app_mod, "default_config", lambda folder: folder)
    monkeypatch.setattr(app_mod, "create_app", lambda cfg: "APP")
    monkeypatch.setattr(waitress, "serve", lambda app, **kw: seen.update(app=app, **kw))
    args = cli.build_parser().parse_args(
        ["serve", "--production", "--work-dir", str(tmp_path), "--host", "0.0.0.0"]
    )
    cli.run_serve(args)
    assert seen == {"app": "APP", "host": "0.0.0.0", "port": 8000, "threads": 4}
