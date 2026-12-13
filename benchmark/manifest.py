"""Benchmark manifests: one JSON-lines file of pair recipes per split, plus hashes.

The test split is frozen: ``write_manifest`` refuses to write into an existing manifest
folder, and ``verify_manifest`` checks every file against the hashes recorded at build
time, including the separate ``TEST_FROZEN.sha256`` file.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from benchmark.recipes import PairRecipe
from benchmark.split import SPLITS, check_no_family_leak

MANIFEST_ROOT = Path(__file__).resolve().parent / "manifests"
FROZEN_NAME = "TEST_FROZEN.sha256"


class ManifestExistsError(Exception):
    pass


class ManifestIntegrityError(Exception):
    pass


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _jsonl(pairs: list[PairRecipe]) -> str:
    return "".join(p.model_dump_json() + "\n" for p in sorted(pairs, key=lambda p: p.pair_id))


def write_manifest(pairs: list[PairRecipe], out_dir: Path, meta: dict[str, Any]) -> dict[str, Any]:
    """Write ``<split>.jsonl`` files, ``manifest.json`` and the frozen test hash.

    Refuses if ``out_dir`` already exists. Checks first that no family is in two splits and
    that all pair ids are unique.
    """
    if out_dir.exists():
        raise ManifestExistsError(
            f"{out_dir} already exists; the test split is frozen. Use a new version folder."
        )
    check_no_family_leak([(p.split, p.family_ids) for p in pairs])
    ids = [p.pair_id for p in pairs]
    if len(ids) != len(set(ids)):
        raise ValueError("duplicate pair ids")
    unknown = {p.split for p in pairs} - set(SPLITS)
    if unknown:
        raise ValueError(f"unknown splits: {sorted(unknown)}")

    out_dir.mkdir(parents=True)
    files: dict[str, dict[str, Any]] = {}
    for split in SPLITS:
        part = [p for p in pairs if p.split == split]
        path = out_dir / f"{split}.jsonl"
        path.write_text(_jsonl(part), encoding="utf-8")
        files[split] = {"file": path.name, "n_pairs": len(part), "sha256": _sha256(path)}
    manifest = {**meta, "splits": files}
    (out_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    (out_dir / FROZEN_NAME).write_text(f"{files['test']['sha256']}  test.jsonl\n", encoding="utf-8")
    return manifest


def load_split(out_dir: Path, split: str) -> list[PairRecipe]:
    lines = (out_dir / f"{split}.jsonl").read_text(encoding="utf-8").splitlines()
    return [PairRecipe.model_validate_json(line) for line in lines if line.strip()]


def verify_manifest(out_dir: Path) -> dict[str, Any]:
    """Raise ManifestIntegrityError if any split file changed since it was written."""
    manifest: dict[str, Any] = json.loads((out_dir / "manifest.json").read_text("utf-8"))
    for split, info in manifest["splits"].items():
        got = _sha256(out_dir / info["file"])
        if got != info["sha256"]:
            raise ManifestIntegrityError(f"{split}: sha256 {got} != recorded {info['sha256']}")
    frozen = (out_dir / FROZEN_NAME).read_text("utf-8").split()[0]
    if frozen != manifest["splits"]["test"]["sha256"]:
        raise ManifestIntegrityError("TEST_FROZEN.sha256 does not match manifest.json")
    return manifest
