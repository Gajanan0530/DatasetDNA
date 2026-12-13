from __future__ import annotations

import json
import logging
from pathlib import Path

import pytest

from datasetdna import __version__
from datasetdna.cli import main
from datasetdna.config import Settings, SizeCaps, load_settings
from datasetdna.logging import JsonFormatter, configure_logging, get_logger


def test_default_settings_load_from_yaml() -> None:
    s = load_settings()
    assert s.seed == 20260101
    assert s.size_caps.min_rows == 100
    assert s.size_caps.max_cols == 2_000


def test_env_overrides_yaml(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("DATASETDNA_SEED", "7")
    assert load_settings().seed == 7


def test_yaml_file_values(tmp_path: Path) -> None:
    p = tmp_path / "c.yaml"
    p.write_text("seed: 3\nsize_caps:\n  min_rows: 5\n", encoding="utf-8")
    s = load_settings(p)
    assert s.seed == 3
    assert s.size_caps.min_rows == 5


def test_missing_yaml_uses_defaults(tmp_path: Path) -> None:
    assert load_settings(tmp_path / "missing.yaml").seed == Settings().seed


def test_non_mapping_yaml_rejected(tmp_path: Path) -> None:
    p = tmp_path / "c.yaml"
    p.write_text("- 1\n- 2\n", encoding="utf-8")
    with pytest.raises(ValueError):
        load_settings(p)


def test_size_caps_order_validated() -> None:
    with pytest.raises(ValueError):
        SizeCaps(min_rows=10, max_rows=5)
    with pytest.raises(ValueError):
        SizeCaps(min_cols=10, max_cols=5)


@pytest.mark.parametrize(
    ("rows", "cols", "ok"),
    [
        (100, 3, True),
        (99, 3, False),
        (100, 2, False),
        (2_000_000, 2_000, True),
        (2_000_001, 3, False),
    ],
)
def test_is_within_caps(rows: int, cols: int, ok: bool) -> None:
    assert Settings().is_within_caps(rows, cols) is ok


def test_json_formatter_includes_extras() -> None:
    record = logging.LogRecord("datasetdna.x", logging.INFO, __file__, 1, "hi %s", ("you",), None)
    record.table_id = "t1"
    out = json.loads(JsonFormatter().format(record))
    assert out["msg"] == "hi you"
    assert out["table_id"] == "t1"
    assert out["level"] == "INFO"


def test_configure_logging_idempotent() -> None:
    configure_logging("DEBUG")
    configure_logging("DEBUG")
    logger = logging.getLogger("datasetdna")
    assert len(logger.handlers) == 1
    assert get_logger("foo").name == "datasetdna.foo"
    assert get_logger("datasetdna.bar").name == "datasetdna.bar"


def test_cli_help_and_version(capsys: pytest.CaptureFixture[str]) -> None:
    assert main([]) == 0
    assert "datasetdna" in capsys.readouterr().out
    with pytest.raises(SystemExit):
        main(["--version"])
    assert __version__ in capsys.readouterr().out
