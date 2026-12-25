"""The frozen Phase 4 model bundle: where it lives and the hash it must have (D-048).

Kept in the package, not in `eval/`, so the server needs no evaluation-only libraries.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

from datasetdna.config import load_settings

FROZEN_BUNDLE_SHA = "c8cf8b702927ad64123c90dfbdc614b9f917f193607d7665c2bec38fd71e5a02"  # D-048


class FrozenBundleError(RuntimeError):
    """The file is not the frozen bundle."""


def bundle_path() -> Path:
    return load_settings().data_cache_dir / "models" / "phase4_bundle.pkl"


def check_bundle(path: Path, want: str = FROZEN_BUNDLE_SHA) -> None:
    got = hashlib.sha256(path.read_bytes()).hexdigest()
    if got != want:
        raise FrozenBundleError(f"bundle {got[:12]}… is not the frozen bundle {want[:12]}… (D-048)")
