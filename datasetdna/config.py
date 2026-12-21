"""Project-wide settings.

Values come from, in order of priority: environment variables prefixed with
``DATASETDNA_``, then ``configs/default.yaml``, then the defaults below.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, Field, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG_PATH = REPO_ROOT / "configs" / "default.yaml"


class SizeCaps(BaseModel):
    """Tables outside these bounds are skipped (spec: scope)."""

    min_rows: int = Field(default=100, ge=1)
    max_rows: int = Field(default=2_000_000, ge=1)
    min_cols: int = Field(default=3, ge=1)
    max_cols: int = Field(default=2_000, ge=1)

    @model_validator(mode="after")
    def _check_order(self) -> SizeCaps:
        if self.min_rows > self.max_rows:
            raise ValueError("min_rows must be <= max_rows")
        if self.min_cols > self.max_cols:
            raise ValueError("min_cols must be <= max_cols")
        return self


class FingerprintChoice(BaseModel):
    """Which fingerprint design and budget to use (owner's Phase 2 choice, D-031)."""

    design: Literal["D1", "D2", "D3"] = "D3"
    budget_kib: int = Field(default=32, ge=1)


class Settings(BaseSettings):
    """All tunable knobs live here so that runs are reproducible."""

    model_config = SettingsConfigDict(
        env_prefix="DATASETDNA_", env_nested_delimiter="__", extra="forbid"
    )

    seed: int = 20260101
    # Fixed per-index salt for one-way hashing. Changing it invalidates every stored fingerprint.
    index_salt: str = "datasetdna-v1-salt"
    size_caps: SizeCaps = SizeCaps()
    fingerprint: FingerprintChoice = FingerprintChoice()
    data_cache_dir: Path = REPO_ROOT / "data" / "cache"
    results_dir: Path = REPO_ROOT / "results"
    log_level: str = "INFO"

    def is_within_caps(self, n_rows: int, n_cols: int) -> bool:
        c = self.size_caps
        return c.min_rows <= n_rows <= c.max_rows and c.min_cols <= n_cols <= c.max_cols


def _read_yaml(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    loaded = yaml.safe_load(path.read_text(encoding="utf-8"))
    if loaded is None:
        return {}
    if not isinstance(loaded, dict):
        raise ValueError(f"{path} must contain a mapping at the top level")
    return loaded


def load_settings(path: Path | None = None) -> Settings:
    """Load settings from YAML; environment variables override YAML values."""
    file_values = _read_yaml(path or DEFAULT_CONFIG_PATH)
    env_only = Settings()  # reads env vars
    env_set = env_only.model_fields_set
    merged = {**file_values, **{k: getattr(env_only, k) for k in env_set}}
    return Settings.model_validate(merged)
