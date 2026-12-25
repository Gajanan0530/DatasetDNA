"""The server runs on a plain install: no dev-only library, no crash on a bad bundle."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

from datasetdna import bundle as fb

DEV_ONLY = ("rapidfuzz", "matplotlib", "wandb", "shap", "pytest", "hypothesis")

PROBE = """
import sys
from importlib.abc import MetaPathFinder

class Block(MetaPathFinder):
    def find_spec(self, name, path=None, target=None):
        if name.split(".")[0] in {blocked!r}:
            raise ModuleNotFoundError(f"blocked: {{name}}")
        return None

sys.meta_path.insert(0, Block())
from pathlib import Path
from datasetdna.api.app import create_app, default_config
cfg = default_config(Path({work!r}))
app = create_app(cfg)
assert app.test_client().get("/api/health").status_code == 200
print("ok", cfg.scorer is None)
"""


def test_server_starts_without_dev_only_libraries(tmp_path: Path) -> None:
    code = PROBE.format(blocked=set(DEV_ONLY), work=str(tmp_path / "crawl"))
    env = {"DATASETDNA_DATA_CACHE_DIR": str(tmp_path)}  # no bundle here
    import os

    out = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, env={**os.environ, **env}
    )
    assert out.returncode == 0, out.stderr[-2000:]
    assert out.stdout.strip() == "ok True"


def test_a_bundle_with_another_hash_means_no_model(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from datasetdna.api import app as app_mod

    bad = tmp_path / "models" / "phase4_bundle.pkl"
    bad.parent.mkdir()
    bad.write_bytes(b"not the frozen bundle")
    monkeypatch.setattr(fb, "bundle_path", lambda: bad)
    assert app_mod.default_config(tmp_path / "crawl").scorer is None


def test_check_bundle_error_is_a_runtime_error(tmp_path: Path) -> None:
    f = tmp_path / "b.pkl"
    f.write_bytes(b"x")
    with pytest.raises(fb.FrozenBundleError, match="frozen bundle"):
        fb.check_bundle(f)
