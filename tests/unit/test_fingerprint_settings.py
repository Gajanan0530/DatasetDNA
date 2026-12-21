"""Tests for datasetdna/fingerprint/settings.py and the fingerprint config."""

from __future__ import annotations

from pathlib import Path

import pytest
from pydantic import ValidationError

from datasetdna.config import FingerprintChoice, Settings, load_settings
from datasetdna.fingerprint.settings import PRESETS, chosen_settings
from datasetdna.fingerprint.table_sketch import D3


def test_default_is_the_owner_choice_d3_at_32_kib() -> None:
    s = chosen_settings(load_settings())
    assert s.method == D3.method
    assert s.resolutions == D3.resolutions
    assert s.row_sampling == D3.row_sampling
    assert s.budget_bytes == 32 * 1024


def test_yaml_and_code_defaults_agree(tmp_path: Path) -> None:
    assert load_settings().fingerprint == Settings().fingerprint
    assert load_settings(tmp_path / "missing.yaml").fingerprint == FingerprintChoice()


@pytest.mark.parametrize("design", sorted(PRESETS))
def test_every_design_maps_to_its_preset(design: str) -> None:
    s = Settings(fingerprint=FingerprintChoice(design=design, budget_kib=8))  # type: ignore[arg-type]
    got = chosen_settings(s)
    assert got.method == PRESETS[design].method
    assert got.budget_bytes == 8 * 1024


def test_unknown_design_and_bad_budget_are_rejected() -> None:
    with pytest.raises(ValidationError):
        FingerprintChoice(design="D9")  # type: ignore[arg-type]
    with pytest.raises(ValidationError):
        FingerprintChoice(budget_kib=0)


def test_env_can_override_the_choice(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("DATASETDNA_FINGERPRINT__BUDGET_KIB", "128")
    assert chosen_settings(load_settings()).budget_bytes == 128 * 1024
