"""Export the API's answers over the crawl index as static files for the read-only demo.

    uv run python -m eval.export_demo [--work-dir DIR] [--out web/demo-public/demo-data]

The real Flask app answers every GET endpoint through its test client, so each file is the
API's own output (D-086). The demo on GitHub Pages reads these files instead of a server:
no uploads, no feedback, nothing stored. Each file is checked against its response schema
(which forbids unknown keys), tables whose licence the release leaves out are refused
(D-082), and the total stays under a size cap.
"""

from __future__ import annotations

import argparse
import json
import shutil
import tempfile
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from pydantic import BaseModel

from datasetdna.api import schemas as s
from datasetdna.api.app import ApiConfig, create_app
from datasetdna.api.service import MAX_SEARCH_LIMIT
from datasetdna.config import load_settings
from eval.build_release import release_basis

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUT = REPO_ROOT / "web" / "demo-public" / "demo-data"  # Vite publicDir, demo build only
MAX_BYTES = 2_000_000


class DemoExportError(RuntimeError):
    """The export would publish something it must not, or is too large."""


def file_id(table_id: str) -> str:
    """A table, family or pair id as a file name: the same rule as web/src/staticApi.ts."""
    return table_id.replace(":", "_").replace("/", "_")


def _get(client: Any, path: str, schema: type[BaseModel]) -> dict[str, Any]:
    res = client.get(path)
    if res.status_code != 200:
        raise DemoExportError(f"{path} answered {res.status_code}")
    body: dict[str, Any] = res.get_json()
    schema.model_validate(body)  # unknown keys fail: the schemas forbid extras
    return body


def collect(work_dir: Path) -> dict[str, dict[str, Any]]:
    """Every file of the demo, by its path under the output folder."""
    with tempfile.TemporaryDirectory(prefix="datasetdna-demo-") as tmp:
        app = create_app(
            ApiConfig(
                work_dir=work_dir,
                scorer=None,
                tmp_root=Path(tmp) / "tmp",
                feedback_path=Path(tmp) / "feedback.sqlite",
                lookups_per_minute=0,
            )
        )
        c = app.test_client()
        files: dict[str, dict[str, Any]] = {
            "health.json": _get(c, "/api/health", s.HealthOut),
            "stats.json": _get(c, "/api/stats", s.StatsOut),
            "graph.json": _get(c, "/api/graph", s.GraphOut),
        }
        files["stats.json"]["feedback"] = 0
        listing = _get(c, f"/api/datasets?limit={MAX_SEARCH_LIMIT}", s.DatasetListOut)
        if listing["total"] > len(listing["items"]):
            raise DemoExportError("more tables than one listing holds")
        files["datasets.json"] = listing
        families: set[str] = set()
        for d in listing["items"]:
            if release_basis(str(d["licence"])) is None:
                raise DemoExportError(f"{d['id']} has a licence the release leaves out")
            tid = d["id"]
            files[f"datasets/{file_id(tid)}.json"] = _get(c, f"/api/datasets/{tid}", s.DatasetOut)
            files[f"relatives/{file_id(tid)}.json"] = _get(
                c, f"/api/datasets/{tid}/relatives", s.RelativesOut
            )
            if d["family_id"]:
                families.add(d["family_id"])
        for fid in sorted(families):
            files[f"families/{file_id(fid)}.json"] = _get(c, f"/api/families/{fid}", s.FamilyOut)
        from datasetdna.api.service import load_context

        for a, b in sorted(load_context(work_dir).edges):  # every scored pair, any order
            files[f"edges/{file_id(a)}__{file_id(b)}.json"] = _get(
                c, f"/api/edges/{a}/{b}", s.EdgeOut
            )
    return files


def write(files: dict[str, dict[str, Any]], out_dir: Path) -> int:
    blobs = {
        k: (json.dumps(v, ensure_ascii=False, sort_keys=True, indent=1) + "\n").encode()
        for k, v in files.items()
    }
    total = sum(len(b) for b in blobs.values())
    if total > MAX_BYTES:
        raise DemoExportError(f"{total} bytes, more than the {MAX_BYTES} cap")
    if out_dir.exists():
        shutil.rmtree(out_dir)
    for rel, blob in sorted(blobs.items()):
        p = out_dir / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(blob)
    return total


def main(argv: Sequence[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--work-dir", type=Path, default=load_settings().data_cache_dir / "crawl")
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = ap.parse_args(argv)
    files = collect(args.work_dir)
    total = write(files, args.out)
    print(f"{len(files)} files, {total} bytes in {args.out}")


if __name__ == "__main__":
    main()
