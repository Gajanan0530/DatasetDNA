"""Phase 4 feature harness: the owner's pair features for every train+val pair.

Reads the sketches built by `eval/phase3_corpus.py` (the Phase 3 store), aligns each
pair both ways with the owner's `match_columns`, and computes the owner's
`pair_features`. Rows are appended to a resumable cache under the gitignored
`data/cache/experiments/phase4_features/`, one JSON line per pair, so a long run can
stop and continue. No cell values are read: only sketches.

Rows are kept in recipe orientation (for a PARENT_OF pair, table ``a`` is the parent),
as `models/train.py` expects. Each pair's group is the base dataset of its table
``a`` (D-045): unrelated pairs borrow table ``b`` from another base, and joining
those bases would chain every base of a split into one group.

Writes `results/phase4_features.json`: counts, timing and the share of missing
values per feature group (aggregates only).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import time
from collections.abc import Collection, Sequence
from dataclasses import dataclass
from multiprocessing import get_context
from pathlib import Path
from typing import Any

import numpy as np

from benchmark.recipes import PairRecipe
from datasetdna.align.column_matcher import match_columns
from datasetdna.features.pair_features import FEATURE_GROUPS, FEATURE_NAMES, GROUPS, pair_features
from datasetdna.index.store import SketchStore
from datasetdna.logging import configure_logging, get_logger
from datasetdna.results import stamp, write_result
from eval import phase3_corpus as pc

log = get_logger(__name__)
RESULT_NAME = "phase4_features"
PROGRESS_EVERY = 100


def cache_dir() -> Path:
    return pc.corpus_dir().parent / "phase4_features"


def names_hash(names: Sequence[str] = FEATURE_NAMES) -> str:
    return hashlib.sha256("\n".join(names).encode()).hexdigest()[:16]


# --------------------------------------------------------------------------- one pair


def pair_row(store: SketchStore, pair: PairRecipe) -> list[float]:
    """The feature row of one pair, in recipe orientation."""
    a, b = store.get(pair.a.key()), store.get(pair.b.key())
    feats = pair_features(a, b, match_columns(b, a), match_columns(a, b))
    if tuple(feats) != tuple(FEATURE_NAMES):
        raise RuntimeError("pair_features returned names out of FEATURE_NAMES order")
    return list(feats.values())


_STATE: dict[str, Any] = {}


def _init_worker(store_path: str) -> None:
    _STATE["store"] = SketchStore(store_path)


def _job(pair: PairRecipe) -> tuple[str, list[float], float]:
    t0 = time.perf_counter()
    row = pair_row(_STATE["store"], pair)
    return pair.pair_id, row, time.perf_counter() - t0


# --------------------------------------------------------------------------- cache


def _encode(x: float) -> float | None:
    return None if math.isnan(x) else x


def read_cache(directory: Path) -> dict[str, dict[str, Any]]:
    """Cached rows by pair id. Refuses a cache written for another feature list."""
    meta_path = directory / "meta.json"
    if not meta_path.exists():
        return {}
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    if meta.get("names_hash") != names_hash():
        raise RuntimeError(
            f"{directory} holds rows for another feature list; delete it and rebuild"
        )
    rows: dict[str, dict[str, Any]] = {}
    path = directory / "rows.jsonl"
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                rec = json.loads(line)
                rows[rec["pair_id"]] = rec
    return rows


def build(
    store_path: Path,
    pairs: Sequence[PairRecipe],
    directory: Path,
    *,
    workers: int = 1,
    max_minutes: float | None = None,
) -> int:
    """Compute and append rows for pairs not yet cached. Returns how many were added."""
    directory.mkdir(parents=True, exist_ok=True)
    done = read_cache(directory)
    (directory / "meta.json").write_text(
        json.dumps({"names_hash": names_hash(), "feature_names": list(FEATURE_NAMES)}),
        encoding="utf-8",
    )
    todo = [p for p in pairs if p.pair_id not in done]
    log.info("feature build", extra={"cached": len(done), "todo": len(todo)})
    deadline = None if max_minutes is None else time.monotonic() + 60 * max_minutes
    added = 0
    with (directory / "rows.jsonl").open("a", encoding="utf-8") as out:

        def keep(pair_id: str, row: list[float], secs: float) -> None:
            rec = {"pair_id": pair_id, "row": [_encode(v) for v in row], "secs": round(secs, 4)}
            out.write(json.dumps(rec) + "\n")
            out.flush()

        if workers <= 1:
            _init_worker(str(store_path))
            try:
                for pair in todo:
                    if deadline is not None and time.monotonic() > deadline:
                        break
                    keep(*_job(pair))
                    added += 1
            finally:
                _STATE.pop("store").close()
        else:
            ctx = get_context("spawn")  # same on every OS; workers open the store themselves
            with ctx.Pool(workers, initializer=_init_worker, initargs=(str(store_path),)) as pool:
                for res in pool.imap_unordered(_job, todo, chunksize=1):
                    keep(*res)
                    added += 1
                    if added % PROGRESS_EVERY == 0:
                        log.info("progress", extra={"added": added, "of": len(todo)})
                    if deadline is not None and time.monotonic() > deadline:
                        pool.terminate()
                        break
    return added


# --------------------------------------------------------------------------- dataset


@dataclass(frozen=True)
class FeatureSet:
    pair_ids: list[str]
    x: np.ndarray
    edge: list[str]
    labels: list[frozenset[str]]
    kind: list[str]
    groups: list[str]
    split: list[str]


def load_dataset(pairs: Sequence[PairRecipe], directory: Path) -> FeatureSet:
    """Every pair's row from the cache, in the order given. Raises if any is missing."""
    rows = read_cache(directory)
    missing = [p.pair_id for p in pairs if p.pair_id not in rows]
    if missing:
        raise RuntimeError(f"{len(missing)} pairs have no cached features; run the build first")
    x = np.array(
        [[np.nan if v is None else v for v in rows[p.pair_id]["row"]] for p in pairs],
        dtype=np.float64,
    ).reshape(len(pairs), len(FEATURE_NAMES))
    return FeatureSet(
        pair_ids=[p.pair_id for p in pairs],
        x=x,
        edge=[p.edge for p in pairs],
        labels=[frozenset(p.labels) if p.edge == "PARENT_OF" else frozenset() for p in pairs],
        kind=[p.kind for p in pairs],
        groups=[p.a.base_id for p in pairs],
        split=[p.split for p in pairs],
    )


def summarize(fs: FeatureSet, secs: Collection[float]) -> dict[str, Any]:
    nan_share = {}
    for g in GROUPS:
        cols = [FEATURE_GROUPS[n] == g for n in FEATURE_NAMES]
        nan_share[g] = round(float(np.isnan(fs.x[:, cols]).mean()), 4)
    s = sorted(secs)
    return {
        "n_pairs": len(fs.pair_ids),
        "n_groups": len(set(fs.groups)),
        "n_features": len(FEATURE_NAMES),
        "names_hash": names_hash(),
        "by_edge": {e: fs.edge.count(e) for e in sorted(set(fs.edge))},
        "nan_share_by_group": nan_share,
        "timing_seconds_per_pair": {
            "median": round(s[len(s) // 2], 4) if s else None,
            "p95": round(s[int(0.95 * (len(s) - 1))], 4) if s else None,
            "max": round(s[-1], 4) if s else None,
            "total": round(sum(s), 1),
        },
    }


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0] if __doc__ else None)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--max-minutes", type=float, default=None)
    parser.add_argument("--no-write", action="store_true")
    args = parser.parse_args(argv)
    configure_logging()
    provenance = stamp()
    pairs = pc.load_pairs()
    directory = cache_dir()
    build(pc.store_path(), pairs, directory, workers=args.workers, max_minutes=args.max_minutes)
    rows = read_cache(directory)
    if any(p.pair_id not in rows for p in pairs):
        log.info("not finished", extra={"cached": len(rows), "of": len(pairs)})
        return
    result = {
        "corpus": pc.corpus_summary(),
        "splits": list(pc.SPLITS_USED),
        **summarize(load_dataset(pairs, directory), [rows[p.pair_id]["secs"] for p in pairs]),
    }
    if args.no_write:
        print(json.dumps(result, indent=2, sort_keys=True))
    else:
        print(write_result(RESULT_NAME, result, provenance=provenance))


if __name__ == "__main__":
    main()
