"""Phase 3 corpus: every train+val table sketched once, plus column-level truth.

Shared by the candidate-recall experiment (`eval/candidate_recall.py`) and the
transform-detection experiment (`eval/transform_detection.py`).

For every distinct table in the train and val pairs of benchmark v2 (never test):
1. rebuild it from its recipe (`benchmark/recipes.py`);
2. canonicalize and sketch it with the chosen settings (D-031: D3 at 32 KiB);
3. store the sketch in a `SketchStore` (D-036) in the gitignored data cache.

For the child of every PARENT_OF pair, a second sketch is stored with the column
names hidden (renamed to `h000`, `h001`, ... in a seeded random order), so the
experiments can check that nothing depends on names.

For every PARENT_OF pair, the true column lineage from parent to child is worked
out from the mutation records (`ColumnLineage`), and saved as kinds and numeric
parameters only (steps, factors, bin counts). Recode mappings, which hold category
values, are never saved.

The data cache keeps one checkpoint file per parent base, so a stopped run resumes.
Raw tables only live in memory while one group is processed.
"""

from __future__ import annotations

import argparse
import json
import time
from collections import defaultdict
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field
from multiprocessing import get_context
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

import benchmark.mutations as m
import datasetdna.fingerprint.column_sketch as cs
import datasetdna.fingerprint.hashing as hashing
import datasetdna.fingerprint.row_sketch as rs
from benchmark.base_tables import load_registry
from benchmark.build_benchmark import CachedLoader
from benchmark.manifest import MANIFEST_ROOT, load_split
from benchmark.recipes import (
    PairRecipe,
    TableRef,
    materialize,
    materialize_root,
    stable_int,
    synthesize_like,
)
from datasetdna.canonical.canonicalize import canonicalize
from datasetdna.canonical.types import MAX_DECIMALS
from datasetdna.config import load_settings
from datasetdna.fingerprint.settings import chosen_settings
from datasetdna.fingerprint.table_sketch import FingerprintSettings, TableSketch, sketch_table
from datasetdna.index.store import SketchStore
from datasetdna.logging import configure_logging, get_logger

log = get_logger(__name__)

MANIFEST_VERSION = "v2"
SPLITS_USED = ("train", "val")  # never "test": the test split is frozen
CORPUS_NAME = "phase3_corpus"
HIDDEN_SUFFIX = ":hidden"
NUMERIC_PARAMS = ("step", "factor", "offset", "n_bins", "rel_scale")
MEMO_MAX_ENTRIES = 4_000_000  # per cache, per worker; cleared when full

# Truth kinds for one child column, from its transforms relative to the parent.
TRUTH_KIND = {
    "round": "rounded",
    "scale": "scaled",
    "standardize": "scaled",
    "bin": "binned",
    "recode": "recoded",
    "integer_encode": "recoded",
    "noise": "noise",
    "one_hot": "one_hot",
    "target_change": "target_change",
    "new": "new",
}

Lineage = dict[str, tuple[str | None, tuple[m.Transform, ...]]]


# --------------------------------------------------------------------------- lineage


def _identity(df: pd.DataFrame) -> Lineage:
    return {str(c): (str(c), ()) for c in df.columns}


def materialize_with_lineage(
    ref: TableRef, load: Callable[[str], pd.DataFrame]
) -> tuple[pd.DataFrame, Lineage]:
    """Like `materialize`, but also the lineage of each column from the recipe's root.

    The root is the base after `root_steps` and the split. A MERGE table maps every
    column to itself. A false friend has no lineage (every column is new).
    """
    if ref.merge_of is not None:
        df = materialize(ref, load)
        return df, _identity(df)
    root = materialize_root(ref, load)
    if ref.false_friend:
        df = synthesize_like(root, np.random.default_rng(ref.seed), ref.false_friend_method)
        return df, {str(c): (None, ()) for c in df.columns}
    if ref.split is not None:
        train, test = m.split_rows(
            root, np.random.default_rng(ref.split.seed), test_frac=ref.split.test_frac
        )
        root = (train if ref.split.part == "train" else test).child
    if not ref.steps:
        return root, _identity(root)
    fns = [(getattr(m, s.name), s.params) for s in ref.steps]
    res = m.compose(root, np.random.default_rng(ref.seed), fns)
    lineage = {str(c): (lin.source, tuple(lin.transforms)) for c, lin in res.col_map.items()}
    return res.child, lineage


def _params(t: m.Transform) -> dict[str, float]:
    return {k: float(t.params[k]) for k in NUMERIC_PARAMS if k in t.params}


def truth_kind(transforms: Sequence[m.Transform]) -> str:
    """One label for a child column's transforms relative to its parent column."""
    if not transforms:
        return "exact"
    if len(transforms) > 1:
        return "composite"
    return TRUTH_KIND.get(transforms[0].kind, "other")


def pair_truth(parent: Lineage, child: Lineage, *, merge: bool) -> dict[str, Any]:
    """Column-level truth for one PARENT_OF pair, from the two lineages.

    Returns ``{"columns": {child_col: {...}}, "dropped": [parent cols]}``. Each child
    column records its parent column (or None) and its truth kind and parameters.
    """
    columns: dict[str, dict[str, Any]] = {}
    if merge:
        for col in child:
            if col in parent:
                columns[col] = {"parent": col, "kind": "exact", "params": []}
            else:
                columns[col] = {"parent": None, "kind": "new", "params": []}
    else:
        by_root: dict[str, list[tuple[str, tuple[m.Transform, ...]]]] = defaultdict(list)
        for pcol, (src, trs) in parent.items():
            if src is not None:
                by_root[src].append((pcol, trs))
        for ccol, (src, trs) in child.items():
            candidates = by_root.get(src, []) if src is not None else []
            if len(candidates) != 1:
                kind = "new" if not candidates else "ambiguous"
                columns[ccol] = {"parent": None, "kind": kind, "params": []}
                continue
            pcol, ptrs = candidates[0]
            if tuple(trs[: len(ptrs)]) != ptrs:
                columns[ccol] = {"parent": None, "kind": "ambiguous", "params": []}
                continue
            rest = trs[len(ptrs) :]
            columns[ccol] = {
                "parent": pcol,
                "kind": truth_kind(rest),
                "params": [_params(t) for t in rest],
            }
    used = {c["parent"] for c in columns.values() if c["parent"] is not None}
    return {"columns": columns, "dropped": sorted(set(parent) - used)}


# --------------------------------------------------------------------------- hidden names


def hidden_names(key: str, columns: Sequence[str]) -> dict[str, str]:
    """Seeded rename of every column to an uninformative name (`h000`, `h001`, ...)."""
    order = np.random.default_rng(stable_int(key, "hide-names")).permutation(len(columns))
    return {str(c): f"h{int(order[i]):03d}" for i, c in enumerate(columns)}


# --------------------------------------------------------------------------- speed


def _attr(module: Any, name: str) -> Any:
    """A module attribute the module does not export (as in Phase 2)."""
    return getattr(module, name)


def _memo_key(value: Any) -> tuple[Any, ...]:
    # The type is part of the key (1, 1.0 and True compare equal but may encode
    # differently), and a zero keeps its sign (-0.0 == 0.0 but repr differs).
    if isinstance(value, float) and value == 0.0:
        return (type(value), repr(value))
    return (type(value), value)


@contextmanager
def reuse_value_hashing() -> Iterator[None]:
    """Memoize the owner's per-value ``hash_value``, ``round_to_step`` and ``decimal_places``.

    The tables of one group are mostly samples of the same base, so the same values
    are rounded and hashed again and again. Both functions are pure, so caching
    them changes no output (tested). The owner's files are not changed: module
    attributes are swapped for the duration of the block, as in Phase 2 (D-030).
    """
    original_hash = hashing.hash_value
    original_round = hashing.round_to_step
    hashes: dict[tuple[Any, ...], int] = {}
    rounded: dict[tuple[Any, ...], float] = {}

    def hash_value(value: object, salt: str) -> int:
        key = (salt, *_memo_key(value))
        got = hashes.get(key)
        if got is None:
            if len(hashes) >= MEMO_MAX_ENTRIES:
                hashes.clear()
            got = hashes[key] = original_hash(value, salt)
        return got

    def round_to_step(x: float, step: float) -> float:
        if x == 0.0:
            return original_round(x, step)
        key = (type(x), x, step)
        got = rounded.get(key)
        if got is None:
            if len(rounded) >= MEMO_MAX_ENTRIES:
                rounded.clear()
            got = rounded[key] = original_round(x, step)
        return got

    original_decimals = _attr(cs, "decimal_places")  # imported there, not exported
    decimals: dict[tuple[float, int], int] = {}

    def decimal_places(values: np.ndarray, max_decimals: int = MAX_DECIMALS) -> int:
        # column_sketch calls this one value at a time; anything else is passed through.
        if values.size != 1:
            return int(original_decimals(values, max_decimals))
        key = (float(values[0]), max_decimals)
        got = decimals.get(key)
        if got is None:
            if len(decimals) >= MEMO_MAX_ENTRIES:
                decimals.clear()
            got = decimals[key] = int(original_decimals(values, max_decimals))
        return got

    targets: list[tuple[Any, str, Any]] = [
        (cs, "decimal_places", decimal_places),
        (hashing, "hash_value", hash_value),
        (hashing, "round_to_step", round_to_step),
        (rs, "hash_value", hash_value),
        (rs, "round_to_step", round_to_step),
    ]
    saved = [(mod, name, getattr(mod, name)) for mod, name, _ in targets]
    for mod, name, fn in targets:
        setattr(mod, name, fn)
    try:
        yield
    finally:
        for mod, name, fn in saved:
            setattr(mod, name, fn)


# --------------------------------------------------------------------------- one group


@dataclass
class GroupOut:
    base_id: str
    pair_ids: list[str]
    sketches: dict[str, TableSketch] = field(default_factory=dict)
    meta: dict[str, dict[str, Any]] = field(default_factory=dict)
    truths: dict[str, dict[str, Any]] = field(default_factory=dict)
    failed: list[str] = field(default_factory=list)


def _sketch(
    df: pd.DataFrame, salt: str, settings: FingerprintSettings
) -> tuple[TableSketch, float]:
    start = time.perf_counter()
    sk = sketch_table(canonicalize(df), salt=salt, settings=settings)
    return sk, time.perf_counter() - start


def build_group(
    pairs: list[PairRecipe],
    load: Callable[[str], pd.DataFrame],
    salt: str,
    settings: FingerprintSettings,
    skip: frozenset[str] = frozenset(),
) -> GroupOut:
    """Sketch every table of one parent base's pairs, and the truth of its PARENT_OF pairs."""
    out = GroupOut(base_id=pairs[0].a.base_id, pair_ids=sorted(p.pair_id for p in pairs))
    lineages: dict[str, Lineage] = {}
    children = {p.b.key() for p in pairs if p.edge == "PARENT_OF"}

    def handle(ref: TableRef) -> None:
        key = ref.key()
        if key in lineages:
            return
        df, lineage = materialize_with_lineage(ref, load)
        lineages[key] = lineage
        if key not in skip:
            sk, secs = _sketch(df, salt, settings)
            out.sketches[key] = sk
            out.meta[key] = {
                "base_id": ref.base_id,
                "n_rows": len(df),
                "n_cols": df.shape[1],
                "sketch_seconds": round(secs, 3),
            }
        if key in children and key + HIDDEN_SUFFIX not in skip:
            names = hidden_names(key, [str(c) for c in df.columns])
            sk, secs = _sketch(df.rename(columns=names), salt, settings)
            out.sketches[key + HIDDEN_SUFFIX] = sk
            out.meta[key + HIDDEN_SUFFIX] = {
                "base_id": ref.base_id,
                "hidden_of": key,
                "name_map": json.dumps(names, sort_keys=True),
                "sketch_seconds": round(secs, 3),
            }

    for pair in sorted(pairs, key=lambda p: p.pair_id):
        try:
            handle(pair.a)
            handle(pair.b)
            if pair.edge == "PARENT_OF":
                out.truths[pair.pair_id] = pair_truth(
                    lineages[pair.a.key()],
                    lineages[pair.b.key()],
                    merge=pair.b.merge_of is not None,
                )
        except Exception as exc:  # recorded, never silently dropped
            log.warning("pair_failed", extra={"pair": pair.pair_id, "err": repr(exc)})
            out.failed.append(pair.pair_id)
    return out


# --------------------------------------------------------------------------- whole corpus


def load_pairs() -> list[PairRecipe]:
    pairs: list[PairRecipe] = []
    for split in SPLITS_USED:
        pairs.extend(load_split(MANIFEST_ROOT / MANIFEST_VERSION, split))
    return sorted(pairs, key=lambda p: p.pair_id)


def group_pairs(pairs: list[PairRecipe]) -> list[list[PairRecipe]]:
    groups: dict[str, list[PairRecipe]] = defaultdict(list)
    for p in pairs:
        groups[p.a.base_id].append(p)
    return sorted(groups.values(), key=lambda g: (-len(g), g[0].a.base_id))


def corpus_dir() -> Path:
    return load_settings().data_cache_dir / "experiments" / CORPUS_NAME


def store_path() -> Path:
    return corpus_dir() / "sketches.sqlite"


def truth_file(base_id: str) -> Path:
    safe = base_id.replace(":", "_").replace("/", "_")
    return corpus_dir() / "truth" / f"{safe}.json"


def load_truths() -> dict[str, dict[str, Any]]:
    """Every saved pair truth, by pair id."""
    out: dict[str, dict[str, Any]] = {}
    for path in sorted((corpus_dir() / "truth").glob("*.json")):
        out.update(json.loads(path.read_text(encoding="utf-8"))["truths"])
    return out


def load_failed() -> list[str]:
    failed: list[str] = []
    for path in sorted((corpus_dir() / "truth").glob("*.json")):
        failed.extend(json.loads(path.read_text(encoding="utf-8"))["failed"])
    return sorted(failed)


_WORKER: dict[str, Any] = {}


def _init_worker(salt: str, settings: FingerprintSettings) -> None:
    configure_logging()
    registry = {t.id: t for t in load_registry().tables}
    _WORKER["salt"] = salt
    _WORKER["settings"] = settings
    _WORKER["load"] = CachedLoader(registry, load_settings().data_cache_dir, keep=3)


def _run(job: tuple[list[PairRecipe], frozenset[str]]) -> GroupOut:
    pairs, skip = job
    with reuse_value_hashing():
        return build_group(pairs, _WORKER["load"], _WORKER["salt"], _WORKER["settings"], skip)


def _save(store: SketchStore, out: GroupOut) -> None:
    for key, sk in out.sketches.items():
        store.put(key, sk, out.meta[key])
    path = truth_file(out.base_id)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    body = {"pair_ids": out.pair_ids, "truths": out.truths, "failed": out.failed}
    tmp.write_text(json.dumps(body, sort_keys=True), encoding="utf-8")
    tmp.replace(path)


def _done(pairs: list[PairRecipe]) -> bool:
    path = truth_file(pairs[0].a.base_id)
    if not path.exists():
        return False
    saved = json.loads(path.read_text(encoding="utf-8"))
    return bool(saved["pair_ids"] == sorted(p.pair_id for p in pairs))


def build_corpus(workers: int, max_minutes: float | None, limit_groups: int | None) -> None:
    configure_logging()
    settings = load_settings()
    fp = chosen_settings(settings)
    groups = group_pairs(load_pairs())
    if limit_groups is not None:
        groups = groups[-limit_groups:]  # the smallest groups: quick pilots
    corpus_dir().mkdir(parents=True, exist_ok=True)
    start = time.perf_counter()
    with SketchStore(store_path()) as store:
        have = frozenset(store.ids())
        jobs = [(g, have) for g in groups if not _done(g)]
        log.info("corpus_start", extra={"groups": len(groups), "todo": len(jobs)})
        if workers <= 1:
            _init_worker(settings.index_salt, fp)
            for job in jobs:
                if max_minutes is not None and time.perf_counter() - start > 60 * max_minutes:
                    break
                _save(store, _run(job))
            return
        ctx = get_context("spawn")
        with ctx.Pool(
            workers, initializer=_init_worker, initargs=(settings.index_salt, fp)
        ) as pool:
            for i, out in enumerate(pool.imap_unordered(_run, jobs), 1):
                _save(store, out)
                log.info(
                    "group_done",
                    extra={"i": i, "of": len(jobs), "base": out.base_id, "failed": len(out.failed)},
                )
                if max_minutes is not None and time.perf_counter() - start > 60 * max_minutes:
                    pool.terminate()
                    break


def corpus_summary() -> dict[str, Any]:
    """Counts and sketch timings, for the result files (no names, no values)."""
    with SketchStore(store_path()) as store:
        ids = store.ids()
        secs = [float(str(store.meta(i).get("sketch_seconds") or 0.0)) for i in ids]
    plain = [i for i in ids if not i.endswith(HIDDEN_SUFFIX)]
    return {
        "n_tables": len(plain),
        "n_hidden_name_copies": len(ids) - len(plain),
        "sketch_seconds_median": round(float(np.median(secs)), 3) if secs else None,
        "sketch_seconds_max": round(max(secs), 3) if secs else None,
        "failed_pairs": load_failed(),
    }


def name_map(meta: Mapping[str, Any]) -> dict[str, str]:
    """The hidden-name map stored with a hidden copy (original name -> hidden name)."""
    loaded: dict[str, str] = json.loads(str(meta["name_map"]))
    return loaded


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Build the Phase 3 sketch corpus.")
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--max-minutes", type=float, default=None)
    parser.add_argument("--limit-groups", type=int, default=None, help="pilot on a few bases")
    args = parser.parse_args(argv)
    build_corpus(args.workers, args.max_minutes, args.limit_groups)


if __name__ == "__main__":
    main()
