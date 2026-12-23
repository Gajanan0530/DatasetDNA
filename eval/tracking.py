"""Offline W&B logging for experiment runs (owner choice: offline only, D-039).

W&B here is a lab notebook, not a downloader: each run's settings and summary numbers
are written to a local folder (`data/cache/wandb/`, gitignored). Nothing is sent over
the network, no account or key is needed, and runs can be synced later by hand if an
account is ever made.

Only aggregate numbers and settings are logged, never names, ids or cell values.
"""

from __future__ import annotations

import os
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from datasetdna.config import load_settings

PROJECT = "datasetdna"


def wandb_dir() -> Path:
    return load_settings().data_cache_dir / "wandb"


def flatten(d: Mapping[str, Any], prefix: str = "") -> dict[str, float | int | str | bool]:
    """Nested numbers to flat ``a/b/c`` keys; lists and None are left out."""
    out: dict[str, float | int | str | bool] = {}
    for key, value in d.items():
        name = f"{prefix}{key}"
        if isinstance(value, Mapping):
            out.update(flatten(value, f"{name}/"))
        elif isinstance(value, bool | int | float | str):
            out[name] = value
    return out


def log_run(name: str, config: Mapping[str, Any], summary: Mapping[str, Any]) -> Path:
    """Log one finished run offline. Returns the folder W&B wrote to."""
    os.environ["WANDB_MODE"] = "offline"
    os.environ["WANDB_SILENT"] = "true"
    os.environ.setdefault("WANDB_DISABLE_GIT", "true")
    import wandb  # imported late so the environment above applies

    directory = wandb_dir()
    directory.mkdir(parents=True, exist_ok=True)
    run = wandb.init(
        project=PROJECT,
        name=name,
        dir=str(directory),
        mode="offline",
        config=flatten(config),
        settings=wandb.Settings(mode="offline", silent=True),
    )
    try:
        for key, value in flatten(summary).items():
            run.summary[key] = value
        run_dir = Path(run.dir).parent
    finally:
        run.finish()
    return run_dir
