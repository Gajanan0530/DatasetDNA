"""Build the v1.0 benchmark release package: hashes and sketches only (Phase 12).

Writes `data/cache/release/datasetdna-benchmark-v1.0/` (gitignored; attached to the
GitHub release by the owner), `release/MANIFEST.sha256` (committed, to check the download)
and `results/phase12_release.json` (counts only).

What goes in (D-081, D-082):

* the frozen manifests of benchmarks v1, v2 and v3-uci, with their table digests;
* the registries: table IDs, names, source URLs, licences and sha256, no data;
* `sketches.sqlite`: one sketch per benchmark table whose base table may be released:
  a publishable licence (CC0, public domain, CC BY; D-018) or OpenML's "Public" label
  (D-082). Experiment-only renamed copies (``:hidden``) are left out;
* `tables.json` (every base table, released or not, and why), `LICENSES.md` (credits),
  a README and `MANIFEST.sha256`.

Never in it: raw data files, cell values, the crawl index or the feedback store.

    uv run python -m eval.build_release
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from collections import Counter
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import yaml

from benchmark.base_tables import is_publishable, normalize_licence
from datasetdna.config import load_settings
from datasetdna.crawl import audit
from datasetdna.index.store import SketchStore
from datasetdna.results import write_result
from eval.phase3_corpus import HIDDEN_SUFFIX

REPO_ROOT = Path(__file__).resolve().parents[1]
VERSION = "v1.0"
NAME = f"datasetdna-benchmark-{VERSION}"
RESULT_NAME = "phase12_release"
REGISTRIES = (
    "benchmark/base_tables.yaml",
    "benchmark/uci_tables.yaml",
    "benchmark/real_family_tables.yaml",
    "benchmark/real_families.yaml",
    "benchmark/known_duplicates.yaml",
)
TABLE_REGISTRIES = REGISTRIES[:3]
BENCHMARKS = ("v1", "v2", "v3-uci")
META_KEYS = ("base_id", "licence", "release_basis", "source", "n_rows", "n_cols")
MAX_BYTES = 2_000_000_000  # GitHub's release asset limit: stop and ask the owner above it


def release_basis(licence: str) -> str | None:
    """Why a base table's sketches may be released, or None if they may not."""
    if is_publishable(licence):
        return "publishable_licence"  # D-018
    if normalize_licence(licence) == "public":
        return "openml_public_label"  # D-082: upload visibility, not a licence grant
    return None


def stores(cache: Path) -> dict[str, Path]:
    """The sketch stores the benchmark experiments built, by source."""
    exp = cache / "experiments"
    return {
        "v2_train_val": exp / "phase3_corpus" / "sketches.sqlite",
        "v2_test": exp / "phase5_test" / "sketches.sqlite",
        "v3_uci": exp / "phase6_uci" / "sketches.sqlite",
    }


def load_tables(root: Path = REPO_ROOT) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    for rel in TABLE_REGISTRIES:
        for t in yaml.safe_load((root / rel).read_text(encoding="utf-8"))["tables"]:
            out.setdefault(str(t["id"]), t)
    return out


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def copy_sketches(
    sources: dict[str, Path], tables: dict[str, dict[str, Any]], out: Path
) -> dict[str, Any]:
    counts: dict[str, Counter[str]] = {}
    with SketchStore(out) as dst:
        for source, path in sources.items():
            c: Counter[str] = Counter()
            with SketchStore(path) as src:
                for tid in sorted(src.ids()):
                    if tid.endswith(HIDDEN_SUFFIX):
                        c["left_out_hidden_copy"] += 1
                        continue
                    base = str(src.meta(tid).get("base_id", ""))
                    licence = str(tables.get(base, {}).get("licence", ""))
                    basis = release_basis(licence) if base in tables else None
                    if basis is None:
                        c["left_out_licence"] += 1
                        continue
                    m = src.meta(tid)
                    dst.put(
                        tid,
                        src.get(tid),
                        {
                            "base_id": base,
                            "licence": licence,
                            "release_basis": basis,
                            "source": source,
                            "n_rows": int(m.get("n_rows") or 0),
                            "n_cols": int(m.get("n_cols") or 0),
                        },
                    )
                    c[basis] += 1
            counts[source] = c
    return {s: dict(sorted(c.items())) for s, c in counts.items()}


def tables_listing(tables: dict[str, dict[str, Any]]) -> list[dict[str, Any]]:
    return [
        {
            "id": tid,
            "name": t.get("name"),
            "licence": t.get("licence"),
            "release_basis": release_basis(str(t.get("licence", ""))),
            "source_url": t.get("original_data_url") or t.get("parquet_url"),
            "sha256": t.get("sha256"),
        }
        for tid, t in sorted(tables.items())
    ]


def licenses_md(listing: list[dict[str, Any]]) -> str:
    lines = [
        "# Licences and credits",
        "",
        "The sketches in this package are derived from the public tables below (salted",
        "hashes, column names and aggregate statistics; no cell values).",
        "",
        "- **publishable_licence:** CC0, public domain or CC BY. CC BY tables are credited",
        "  to their creators at the source URL.",
        '- **openml_public_label:** OpenML\'s licence field reads "Public". That is the',
        "  upload's visibility on OpenML, not a licence grant; check the source before reuse.",
        "- **not released:** any other licence (GPL, non-commercial, NA). These tables appear",
        "  only by ID, source URL and sha256 in `tables.json`; no sketch of them is included.",
        "",
        "| Table | Name | Licence | Release basis | Source |",
        "|---|---|---|---|---|",
    ]
    for t in listing:
        basis = t["release_basis"] or "not released"
        lines.append(f"| {t['id']} | {t['name']} | {t['licence']} | {basis} | {t['source_url']} |")
    return "\n".join(lines) + "\n"


PACKAGE_README = """# DatasetDNA benchmark {version}

Benchmark pairs for dataset lineage, released as hashes and sketches only.

- `manifests/<v1|v2|v3-uci>/`: the frozen pair manifests (train, val, test) and table
  digests. `TEST_FROZEN.sha256` pins each test split.
- `registries/`: the base tables (IDs, names, source URLs, licences, sha256) and the
  documented real families. No data.
- `sketches.sqlite`: one fingerprint per released benchmark table, in DatasetDNA's sketch
  format (`datasetdna.index.store.SketchStore`). Fingerprints hold salted hashes, column
  names and aggregate statistics, never cell values.
- `tables.json`: every base table, whether its sketches are released and why.
- `LICENSES.md`: licences and credits. `MANIFEST.sha256`: checksums of every file.

**Salt.** The sketches use the salt committed in the DatasetDNA repository, so sketches
you make with the same code version can be compared with these. A deployment should use
its own salt (`DATASETDNA_INDEX_SALT`); its sketches are then not comparable with these.

**Rebuild the tables.** Download each base table from its source URL, check its sha256,
and run the benchmark generator at the commit each manifest records.
"""


def build(out_dir: Path, cache: Path, root: Path = REPO_ROOT) -> dict[str, Any]:
    shutil.rmtree(out_dir, ignore_errors=True)
    out_dir.mkdir(parents=True)
    for v in BENCHMARKS:
        shutil.copytree(root / "benchmark" / "manifests" / v, out_dir / "manifests" / v)
    (out_dir / "registries").mkdir()
    for rel in REGISTRIES:
        shutil.copy2(root / rel, out_dir / "registries" / Path(rel).name)
    tables = load_tables(root)
    sketches = copy_sketches(stores(cache), tables, out_dir / "sketches.sqlite")
    listing = tables_listing(tables)
    (out_dir / "tables.json").write_text(json.dumps(listing, indent=1) + "\n", encoding="utf-8")
    (out_dir / "LICENSES.md").write_text(licenses_md(listing), encoding="utf-8")
    (out_dir / "README.md").write_text(PACKAGE_README.format(version=VERSION), encoding="utf-8")
    files = sorted(p for p in out_dir.rglob("*") if p.is_file())
    manifest = "".join(f"{sha256(p)}  {p.relative_to(out_dir).as_posix()}\n" for p in files)
    (out_dir / "MANIFEST.sha256").write_text(manifest, encoding="utf-8")
    total = sum(p.stat().st_size for p in out_dir.rglob("*") if p.is_file())
    with SketchStore(out_dir / "sketches.sqlite") as st:
        meta_keys = sorted({k for tid in st.ids() for k in st.meta(tid)})
        n_sketches = len(st.ids())
    basis = Counter(str(t["release_basis"]) for t in listing)
    return {
        "version": VERSION,
        "files": len(files) + 1,
        "bytes": total,
        "manifest_sha256": hashlib.sha256(manifest.encode()).hexdigest(),
        "sketches": n_sketches,
        "sketches_by_source": sketches,
        "base_tables_by_release_basis": dict(sorted(basis.items())),
        "checks": {
            "no_raw_data_files": not audit.leftover_data_files(out_dir),
            "metadata_keys_expected": set(meta_keys) <= set(META_KEYS),
            "under_asset_limit": total < MAX_BYTES,
        },
    }


def main(argv: Sequence[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=(__doc__ or "").split("\n")[0])
    ap.parse_args(argv)
    cache = load_settings().data_cache_dir
    out_dir = cache / "release" / NAME
    info = build(out_dir, cache)
    if not all(info["checks"].values()):
        raise SystemExit(f"release checks failed: {info['checks']}")
    print(out_dir)
    # The result first: a new file outside results/ would mark its provenance dirty.
    print(write_result(RESULT_NAME, info))
    (REPO_ROOT / "release").mkdir(exist_ok=True)
    shutil.copy2(out_dir / "MANIFEST.sha256", REPO_ROOT / "release" / "MANIFEST.sha256")


if __name__ == "__main__":
    main()
