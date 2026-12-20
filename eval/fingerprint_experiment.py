"""Phase 2 experiment: how well do the three fingerprint designs estimate overlap?

For every train+val pair (never test) this script:

1. builds both tables, canonicalizes them, and fingerprints each one with
   the owner's ``sketch_table`` for designs D1, D2 and D3 at 8, 32 and
   128 KiB;
2. works out the true overlap from the full tables (the "oracle"):
   per shared column, the share of the child's distinct values that are in
   the parent, both exactly and after rounding the parent to each step of
   its resolution ladder; and, for D2 and D3, the share of the child's rows
   that appear in the parent;
3. compares each sketch estimate with the truth.

Only aggregate error statistics are written, to
``results/phase2_fingerprint_designs.json``. No raw value, no hash and no
column name reaches the result file. The salt is never written.

Two choices worth knowing (decision D-030):

* Two tables can end up at different ``k`` after shrinking. Sketches are
  compared after cutting both to the smaller ``k`` (the prefix property
  from loop 3 makes that the same as building at the smaller ``k``).
* ``sketch_table`` rebuilds the full-size column sketches and row hashes
  for every call, though they do not depend on the budget, and the three
  designs hash the same cells. While one table is sketched,
  ``_share_budget_free_work`` memoizes those owner functions, so each piece
  of work runs once. Outputs are identical
  (``tests/unit/test_fingerprint_experiment.py`` checks this).
"""

from __future__ import annotations

import argparse
import json
import math
import time
from collections import OrderedDict, defaultdict
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field, replace
from multiprocessing import TimeoutError as PoolTimeout
from multiprocessing import get_context
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

import datasetdna.fingerprint.column_sketch as cs
import datasetdna.fingerprint.row_sketch as rs
import datasetdna.fingerprint.table_sketch as ts
from benchmark.base_tables import load_registry
from benchmark.build_benchmark import CachedLoader
from benchmark.manifest import MANIFEST_ROOT, load_split
from benchmark.recipes import PairRecipe, TableRef, materialize
from datasetdna.canonical.canonicalize import CanonicalTable, canonicalize
from datasetdna.canonical.types import ColumnInfo, ColumnKind
from datasetdna.config import load_settings
from datasetdna.fingerprint.column_sketch import ValueSketch, estimate_containment
from datasetdna.fingerprint.hashing import (
    DEFAULT_MAX_LEVELS,
    MISSING_HASH,
    hash_value,
    resolution_ladder,
    round_to_step,
)
from datasetdna.fingerprint.row_sketch import anchor_value, estimate_row_containment
from datasetdna.fingerprint.table_sketch import D1, D2, D3, FingerprintSettings, TableSketch
from datasetdna.logging import configure_logging, get_logger
from datasetdna.results import write_result

log = get_logger("eval.fingerprint_experiment")

RESULT_NAME = "phase2_fingerprint_designs"
MANIFEST_VERSION = "v2"
SPLITS_USED = ("train", "val")  # never "test": the test split is frozen
DESIGNS: dict[str, FingerprintSettings] = {"D1": D1, "D2": D2, "D3": D3}
BUDGETS_KIB = (8, 32, 128)
ROW_MAP_MIN_TRUTH = (
    0.9  # a column joins the oracle row key if its true containment is at least this
)
SIZE_RATIO_EDGES = (0.01, 0.1, 0.5, 1.0)
CACHE_MAX_CELLS = 15_000_000  # per worker; the current pair's two tables are always kept
_FOLD_MULT = np.uint64(0x9E3779B97F4A7C15)
_FOLD_SHIFT = np.uint64(29)

Config = tuple[str, int]  # (design name, budget in KiB)


def configs() -> list[Config]:
    return [(d, b) for d in DESIGNS for b in BUDGETS_KIB]


# --------------------------------------------------------------------------- sketches


HASH_MEMO_MAX_BYTES = 600_000_000  # per worker; past this, hashes are recomputed
ROUNDED_CACHE_MAX_BYTES = 300_000_000  # per table, for the oracle's rounded sets


def _attr(module: Any, name: str) -> Any:
    """A module attribute looked up by name (the owner modules do not export these)."""
    return getattr(module, name)


@contextmanager
def _patched(targets: list[tuple[Any, str, Any]]) -> Iterator[None]:
    """Swap module attributes for the duration of the block, then restore them."""
    originals = [(mod, name, getattr(mod, name)) for mod, name, _ in targets]
    for mod, name, fn in targets:
        setattr(mod, name, fn)
    try:
        yield
    finally:
        for mod, name, fn in originals:
            setattr(mod, name, fn)


@contextmanager
def _share_budget_free_work() -> Iterator[None]:
    """Reuse work that does not depend on the budget or design, within one table.

    Two layers, both pure memoization of the owner's functions:

    * the full column sketches and row data, across the budgets of one design
      (``sketch_table`` would otherwise rebuild them for every budget);
    * the per-column hash arrays (exact, rounded and anchor), across designs:
      D1, D2 and D3 all hash the same cells. Keys use the column name, which
      is unique within one canonical table. Cached arrays are read-only, so
      any in-place change by a caller would raise instead of corrupting the
      cache. Past ``HASH_MEMO_MAX_BYTES`` new arrays are not cached.

    Only valid while a single table is being sketched: no key holds the table,
    and the caches are dropped on exit.
    """
    cache: dict[tuple[Any, ...], Any] = {}
    memo: dict[tuple[Any, ...], np.ndarray] = {}
    memo_bytes = [0]
    orig_full = _attr(ts, "_full_columns")
    orig_rows = _attr(ts, "_compute_row_data")
    orig_exact = _attr(cs, "hash_column")
    orig_rounded = _attr(cs, "hash_column_rounded")
    orig_anchor = _attr(rs, "anchor_hashes")

    def remember(key: tuple[Any, ...], compute: Callable[[], np.ndarray]) -> np.ndarray:
        if key[1] is None:  # unnamed series: no safe key
            return compute()
        if key not in memo:
            arr = compute()
            if memo_bytes[0] + arr.nbytes > HASH_MEMO_MAX_BYTES:
                return arr
            arr.setflags(write=False)
            memo[key] = arr
            memo_bytes[0] += arr.nbytes
        return memo[key]

    def exact(values: pd.Series, salt: str) -> np.ndarray:
        return remember(("exact", values.name, len(values), salt), lambda: orig_exact(values, salt))

    def rounded(values: pd.Series, step: float, salt: str) -> np.ndarray:
        return remember(
            ("rounded", values.name, len(values), step, salt),
            lambda: orig_rounded(values, step, salt),
        )

    def anchor(values: pd.Series, kind: ColumnKind, salt: str) -> np.ndarray:
        return remember(
            ("anchor", values.name, len(values), kind, salt),
            lambda: orig_anchor(values, kind, salt),
        )

    def full(
        table: CanonicalTable,
        infos: dict[str, ColumnInfo],
        salt: str,
        settings: FingerprintSettings,
    ) -> Any:
        key = ("columns", salt, settings.method, settings.resolutions)
        if key not in cache:
            cache[key] = orig_full(table, infos, salt, settings)
        return cache[key]

    def rows(table: CanonicalTable, *, salt: str, sampling: Any, rate: float) -> Any:
        key = ("rows", salt, sampling, rate)
        if key not in cache:
            cache[key] = orig_rows(table, salt=salt, sampling=sampling, rate=rate)
        return cache[key]

    # Each owner module looks these names up in its own globals, so each is
    # patched where it is called.
    with _patched(
        [
            (ts, "_full_columns", full),
            (ts, "_compute_row_data", rows),
            (cs, "hash_column", exact),
            (cs, "hash_column_rounded", rounded),
            (rs, "hash_column", exact),
            (rs, "anchor_hashes", anchor),
        ]
    ):
        yield


def sketch_all(table: CanonicalTable, salt: str) -> dict[Config, TableSketch]:
    """Every design at every budget, for one table."""
    out: dict[Config, TableSketch] = {}
    with _share_budget_free_work():
        for name, design in DESIGNS.items():
            for kib in BUDGETS_KIB:
                settings = replace(design, budget_bytes=kib * 1024)
                out[(name, kib)] = ts.sketch_table(table, salt=salt, settings=settings)
    return out


def truncate(vs: ValueSketch, k: int) -> ValueSketch:
    """``vs`` cut to its first ``k`` slots (a no-op if it is already that small)."""
    if k >= vs.k:
        return vs
    return replace(vs, k=k, values=vs.values[:k])


def compare_at_common_k(child: ValueSketch, parent: ValueSketch) -> float:
    """``estimate_containment`` after cutting both sketches to the smaller ``k``."""
    k = min(child.k, parent.k)
    return estimate_containment(truncate(child, k), truncate(parent, k))


# --------------------------------------------------------------------------- oracle


@dataclass
class TableEntry:
    """One table, fingerprinted, with what the oracle needs about it."""

    table: CanonicalTable
    infos: dict[str, ColumnInfo]
    sketches: dict[Config, TableSketch]
    sketch_seconds: float
    salt: str
    _codes: dict[str, tuple[np.ndarray, Any, np.ndarray]] = field(default_factory=dict)
    _rounded: dict[tuple[str, float], np.ndarray] = field(default_factory=dict)
    _rounded_bytes: int = 0
    _coarse: dict[str, np.ndarray] = field(default_factory=dict)

    @property
    def n_rows(self) -> int:
        return self.table.n_rows

    def _factorized(self, name: str) -> tuple[np.ndarray, Any, np.ndarray]:
        """Row codes (-1 = missing), the distinct values, and the hash of each."""
        if name not in self._codes:
            codes, uniques = pd.factorize(self.table.data[name], use_na_sentinel=True)
            hashes = np.array([hash_value(u, self.salt) for u in uniques], dtype=np.uint64)
            self._codes[name] = (np.asarray(codes), uniques, hashes)
        return self._codes[name]

    def _per_row(self, name: str, per_distinct: np.ndarray) -> np.ndarray:
        codes = self._factorized(name)[0]
        out = np.full(len(codes), MISSING_HASH, dtype=np.uint64)
        present = codes >= 0
        out[present] = per_distinct[codes[present]]
        return out

    def exact_set(self, name: str) -> np.ndarray:
        """The column's distinct value hashes, sorted (missing values excluded)."""
        return np.unique(self._factorized(name)[2])

    def exact_row_hashes(self, name: str) -> np.ndarray:
        return self._per_row(name, self._factorized(name)[2])

    def coarse_row_hashes(self, name: str) -> np.ndarray:
        """Per-row anchor hashes (2 significant figures for NUMERIC, exact otherwise)."""
        if self.infos[name].kind != ColumnKind.NUMERIC:
            return self.exact_row_hashes(name)
        if name not in self._coarse:
            values = self._factorized(name)[1]
            coarse = np.array(
                [hash_value(anchor_value(float(u)), self.salt) for u in values], dtype=np.uint64
            )
            self._coarse[name] = self._per_row(name, coarse)
        return self._coarse[name]

    def ladder(self, name: str) -> tuple[float, ...]:
        """The full resolution ladder ``sketch_column`` would use for this column."""
        info = self.infos[name]
        if info.kind != ColumnKind.NUMERIC:
            return ()
        floats = self.table.data[name].dropna().to_numpy(dtype=np.float64)
        if floats.size == 0:
            return ()
        max_abs = float(np.abs(floats).max())
        return resolution_ladder(info.decimals or 0, max_abs, DEFAULT_MAX_LEVELS)

    def rounded_set(self, name: str, step: float) -> np.ndarray:
        """Distinct hashes of the column rounded to ``step``, sorted.

        Cached up to ``ROUNDED_CACHE_MAX_BYTES`` per table, then recomputed:
        wide numeric tables would otherwise hold several GB of sets.
        """
        key = (name, step)
        if key in self._rounded:
            return self._rounded[key]
        values = self._factorized(name)[1]
        arr = np.unique(
            np.array(
                [hash_value(round_to_step(float(u), step), self.salt) for u in values],
                dtype=np.uint64,
            )
        )
        if self._rounded_bytes + arr.nbytes <= ROUNDED_CACHE_MAX_BYTES:
            self._rounded[key] = arr
            self._rounded_bytes += arr.nbytes
        return arr


def build_entry(df: pd.DataFrame, salt: str) -> TableEntry:
    table = canonicalize(df)
    infos = {c.name: c for c in table.columns if c.kept}
    start = time.perf_counter()
    sketches = sketch_all(table, salt)
    return TableEntry(
        table=table,
        infos=infos,
        sketches=sketches,
        sketch_seconds=time.perf_counter() - start,
        salt=salt,
    )


def containment(child: np.ndarray, parent: np.ndarray) -> float:
    """True share of ``child``'s distinct values found in ``parent`` (0.0 if empty).

    Both arguments are arrays of distinct hashes.
    """
    if child.size == 0:
        return 0.0
    return float(np.isin(child, parent, assume_unique=True).mean())


def row_containment(
    child: TableEntry, parent: TableEntry, columns: Sequence[str], coarse: set[str]
) -> float:
    """True share of the child's rows whose key over ``columns`` is in the parent."""

    # Each row's key is folded into one 64-bit number, so a 1,600-column
    # table never holds 1,600-int tuples per row. Two different keys share a
    # number with odds of about rows**2 / 2**64: negligible here.
    def keys(entry: TableEntry) -> np.ndarray:
        acc = np.zeros(entry.n_rows, dtype=np.uint64)
        for c in columns:
            h = entry.coarse_row_hashes(c) if c in coarse else entry.exact_row_hashes(c)
            acc = acc * _FOLD_MULT + h
            acc ^= acc >> _FOLD_SHIFT
        return acc

    if child.n_rows == 0:
        return 0.0
    return float(np.isin(keys(child), keys(parent)).mean())


def size_bucket(ratio: float) -> str:
    lo = 0.0
    for edge in SIZE_RATIO_EDGES:
        if ratio < edge:
            return f"[{lo:g},{edge:g})"
        lo = edge
    return f">={lo:g}"


def evaluate_pair(
    pair: PairRecipe, child: TableEntry, parent: TableEntry
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Column and row records for one pair. ``b`` is the child, ``a`` the parent."""
    shared = [n for n in child.infos if n in parent.infos]
    ratio = child.n_rows / parent.n_rows if parent.n_rows else math.inf
    base = {
        "pair_id": pair.pair_id,
        "kind": pair.kind,
        "edge": pair.edge,
        "size_bucket": size_bucket(ratio),
    }

    truths: dict[str, dict[str, Any]] = {}
    for name in shared:
        child_set = child.exact_set(name)
        true_exact = containment(child_set, parent.exact_set(name))
        ladder = parent.ladder(name) if child.infos[name].kind == ColumnKind.NUMERIC else ()
        by_step = {s: containment(child_set, parent.rounded_set(name, s)) for s in ladder}
        truths[name] = {
            "exact": true_exact,
            "by_step": by_step,
            "best": max([true_exact, *by_step.values()]),
            "numeric": bool(ladder),
            "column_kind": str(child.infos[name].kind),
        }

    col_records: list[dict[str, Any]] = []
    for cfg in configs():
        c_sk, p_sk = child.sketches[cfg], parent.sketches[cfg]
        for name in shared:
            t = truths[name]
            c_col, p_col = c_sk.column(name), p_sk.column(name)
            est_exact = compare_at_common_k(c_col.exact, p_col.exact)
            avail = {step: vs for step, vs in p_col.rounded}
            est_levels = [compare_at_common_k(c_col.exact, vs) for vs in avail.values()]
            true_avail = [t["by_step"][s] for s in avail if s in t["by_step"]]
            col_records.append(
                {
                    **base,
                    "design": cfg[0],
                    "budget_kib": cfg[1],
                    "column_kind": t["column_kind"],
                    "numeric": t["numeric"],
                    "true_exact": t["exact"],
                    "est_exact": est_exact,
                    "true_best_full": t["best"],
                    "true_best_avail": max([t["exact"], *true_avail]),
                    "est_best": max([est_exact, *est_levels]),
                    "levels_avail": len(avail),
                    "levels_full": len(t["by_step"]),
                }
            )

    # Oracle row key: shared columns the child mostly took over unchanged
    # (exact), plus numeric ones it took over after rounding (coarse).
    exact_cols = [n for n in shared if truths[n]["exact"] >= ROW_MAP_MIN_TRUTH]
    coarse_cols = [
        n
        for n in shared
        if truths[n]["numeric"]
        and truths[n]["exact"] < ROW_MAP_MIN_TRUTH
        and truths[n]["best"] >= ROW_MAP_MIN_TRUTH
    ]
    key_cols = exact_cols + coarse_cols
    # A key made only of low-cardinality columns (yes/no, a class label)
    # matches almost any table, so it says nothing about shared rows.
    high_card = [n for n in key_cols if not child.infos[n].low_cardinality]
    key_status = "ok" if high_card else ("low_cardinality_only" if key_cols else "none")
    true_row = (
        row_containment(child, parent, key_cols, set(coarse_cols)) if key_status == "ok" else None
    )
    column_map = {n: n for n in key_cols}
    row_records: list[dict[str, Any]] = []
    for cfg in configs():
        c_rows, p_rows = child.sketches[cfg].rows, parent.sketches[cfg].rows
        if c_rows is None or p_rows is None:
            continue  # D1 has no row sketch
        row_records.append(
            {
                **base,
                "design": cfg[0],
                "budget_kib": cfg[1],
                "key_status": key_status,
                "true_row": true_row,
                "est_row": None
                if true_row is None
                else estimate_row_containment(c_rows, p_rows, column_map, coarse=coarse_cols),
                "n_key_columns": len(key_cols),
                "n_coarse": len(coarse_cols),
                "child_rows_sampled": len(c_rows.rows),
                "parent_rows_sampled": len(p_rows.rows),
            }
        )
    return col_records, row_records


def table_records(key: str, entry: TableEntry) -> list[dict[str, Any]]:
    """Size facts about one table's sketches (no names, no values)."""
    out = []
    for cfg, sk in entry.sketches.items():
        out.append(
            {
                "table": key,
                "design": cfg[0],
                "budget_kib": cfg[1],
                "size_bytes": sk.size_bytes(),
                "over_budget": sk.over_budget,
                "k": sk.k,
                "max_levels": sk.max_levels,
                "max_rows": sk.max_rows,
                "n_cols": len(sk.columns),
                "n_rows": entry.n_rows,
            }
        )
    return out


# --------------------------------------------------------------------------- driver


@dataclass
class GroupResult:
    columns: list[dict[str, Any]] = field(default_factory=list)
    rows: list[dict[str, Any]] = field(default_factory=list)
    tables: list[dict[str, Any]] = field(default_factory=list)
    sketch_seconds: list[float] = field(default_factory=list)
    failed: list[str] = field(default_factory=list)


_WORKER: dict[str, Any] = {}


def _init_worker(salt: str) -> None:
    settings = load_settings()
    registry = {t.id: t for t in load_registry().tables}
    _WORKER["salt"] = salt
    _WORKER["load"] = CachedLoader(registry, settings.data_cache_dir, keep=3)


def run_group(
    pairs: list[PairRecipe],
    salt: str,
    load: Callable[[str], pd.DataFrame],
    max_cells: int = CACHE_MAX_CELLS,
) -> GroupResult:
    """Evaluate a list of pairs, building each distinct table once (LRU cache by size)."""
    cache: OrderedDict[str, TableEntry] = OrderedDict()
    seen: set[str] = set()
    result = GroupResult()

    def entry(ref: TableRef) -> TableEntry:
        key = ref.key()
        if key in cache:
            cache.move_to_end(key)
            return cache[key]
        built = build_entry(materialize(ref, load), salt)
        if key not in seen:
            seen.add(key)
            result.tables.extend(table_records(key, built))
            result.sketch_seconds.append(built.sketch_seconds)
        cache[key] = built
        while len(cache) > 2 and sum(_cells(e) for e in cache.values()) > max_cells:
            cache.popitem(last=False)
        return built

    for pair in pairs:
        try:
            parent, child = entry(pair.a), entry(pair.b)
            cols, rows = evaluate_pair(pair, child, parent)
        except Exception as exc:  # recorded, never silently dropped
            log.warning("pair_failed", extra={"pair": pair.pair_id, "err": repr(exc)})
            result.failed.append(pair.pair_id)
            continue
        result.columns.extend(cols)
        result.rows.extend(rows)
    return result


def _cells(entry: TableEntry) -> int:
    return entry.n_rows * len(entry.infos)


def group_file(checkpoint_dir: Path, pairs: list[PairRecipe]) -> Path:
    """Where one group's records are kept between runs (gitignored data cache)."""
    base = pairs[0].a.base_id.replace(":", "_").replace("/", "_")
    return checkpoint_dir / f"{base}.json"


def _run_group_in_worker(job: tuple[list[PairRecipe], Path | None]) -> GroupResult:
    """Run one group, or load it if an earlier run already finished it."""
    pairs, checkpoint_dir = job
    path = None if checkpoint_dir is None else group_file(checkpoint_dir, pairs)
    ids = sorted(p.pair_id for p in pairs)
    if path is not None and path.exists():
        saved = json.loads(path.read_text(encoding="utf-8"))
        if saved["pair_ids"] == ids:
            return GroupResult(**saved["result"])
    result = run_group(pairs, _WORKER["salt"], _WORKER["load"])
    if path is not None:
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps({"pair_ids": ids, "result": asdict(result)}), encoding="utf-8")
        tmp.replace(path)
    return result


def group_pairs(pairs: list[PairRecipe]) -> list[list[PairRecipe]]:
    """Pairs grouped by parent base, biggest groups first (better load balance)."""
    groups: dict[str, list[PairRecipe]] = defaultdict(list)
    for p in sorted(pairs, key=lambda p: (p.a.base_id, p.a.key(), p.pair_id)):
        groups[p.a.base_id].append(p)
    return sorted(groups.values(), key=lambda g: (-len(g), g[0].a.base_id))


# --------------------------------------------------------------------------- aggregation


def error_stats(est: Sequence[float], true: Sequence[float]) -> dict[str, Any]:
    if not est:
        return {"n": 0}
    err = np.asarray(est, dtype=np.float64) - np.asarray(true, dtype=np.float64)
    abs_err = np.abs(err)
    return {
        "n": int(err.size),
        "mae": round(float(abs_err.mean()), 4),
        "bias": round(float(err.mean()), 4),
        "p90_abs_err": round(float(np.quantile(abs_err, 0.9)), 4),
        "share_abs_err_over_0.1": round(float((abs_err > 0.1).mean()), 4),
        "mean_true": round(float(np.mean(true)), 4),
        "mean_est": round(float(np.mean(est)), 4),
    }


def _by(records: list[dict[str, Any]], *keys: str) -> dict[str, list[dict[str, Any]]]:
    out: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in records:
        out["/".join(str(r[k]) for k in keys)].append(r)
    return dict(sorted(out.items()))


def _stats(rs: list[dict[str, Any]], est: str, true: str) -> dict[str, Any]:
    return error_stats([r[est] for r in rs], [r[true] for r in rs])


def aggregate(result: GroupResult) -> dict[str, Any]:
    by_cfg_cols = _by(result.columns, "design", "budget_kib")
    by_cfg_rows = _by(result.rows, "design", "budget_kib")
    by_cfg_tables = _by(result.tables, "design", "budget_kib")
    per_config: dict[str, Any] = {}
    for cfg_key in sorted(set(by_cfg_cols) | set(by_cfg_rows) | set(by_cfg_tables)):
        cols = by_cfg_cols.get(cfg_key, [])
        related = [r for r in cols if r["edge"] == "PARENT_OF"]
        unrelated = [r for r in cols if r["kind"] in ("unrelated", "false_friend")]
        numeric = [r for r in related if r["numeric"]]
        rounding_matters = [r for r in numeric if r["true_best_full"] >= r["true_exact"] + 0.1]
        rows_all = by_cfg_rows.get(cfg_key, [])
        rows = [r for r in rows_all if r["key_status"] == "ok"]
        both = [r for r in rows if r["child_rows_sampled"] and r["parent_rows_sampled"]]
        tables = by_cfg_tables.get(cfg_key, [])
        sizes = np.array([t["size_bytes"] for t in tables], dtype=np.float64)
        per_config[cfg_key] = {
            "exact_containment": {
                "all_pairs": _stats(cols, "est_exact", "true_exact"),
                "by_kind": {
                    k: _stats(v, "est_exact", "true_exact") for k, v in _by(cols, "kind").items()
                },
                "by_size_bucket_parent_of": {
                    k: _stats(v, "est_exact", "true_exact")
                    for k, v in _by(related, "size_bucket").items()
                },
                "by_column_kind_parent_of": {
                    k: _stats(v, "est_exact", "true_exact")
                    for k, v in _by(related, "column_kind").items()
                },
            },
            "best_rounded_containment_numeric_parent_of": {
                "estimator_error": _stats(numeric, "est_best", "true_best_avail"),
                "vs_full_ladder_truth": _stats(numeric, "est_best", "true_best_full"),
                "rounding_matters_subset": _stats(rounding_matters, "est_best", "true_best_full"),
                "exact_only_on_rounding_matters_subset": _stats(
                    rounding_matters, "est_exact", "true_best_full"
                ),
                "mean_levels_avail": round(
                    float(np.mean([r["levels_avail"] for r in numeric])) if numeric else 0.0, 3
                ),
                "mean_levels_full": round(
                    float(np.mean([r["levels_full"] for r in numeric])) if numeric else 0.0, 3
                ),
            },
            "unrelated_and_false_friend_columns": {
                "exact": _stats(unrelated, "est_exact", "true_exact"),
                "best": _stats(unrelated, "est_best", "true_best_avail"),
                "share_est_best_at_least_0.5": round(
                    float(np.mean([r["est_best"] >= 0.5 for r in unrelated])) if unrelated else 0.0,
                    4,
                ),
                "share_true_best_at_least_0.5": round(
                    float(np.mean([r["true_best_avail"] >= 0.5 for r in unrelated]))
                    if unrelated
                    else 0.0,
                    4,
                ),
            },
            "row_containment": {
                "key_status_counts": {k: len(v) for k, v in _by(rows_all, "key_status").items()},
                "all_pairs": _stats(rows, "est_row", "true_row"),
                "by_kind": {
                    k: _stats(v, "est_row", "true_row") for k, v in _by(rows, "kind").items()
                },
                "by_size_bucket": {
                    k: _stats(v, "est_row", "true_row") for k, v in _by(rows, "size_bucket").items()
                },
                "share_with_no_sampled_rows": round(
                    1 - len(both) / len(rows) if rows else 0.0,
                    4,
                ),
                "both_sides_sampled": _stats(both, "est_row", "true_row"),
                "both_sides_sampled_by_kind": {
                    k: _stats(v, "est_row", "true_row") for k, v in _by(both, "kind").items()
                },
            },
            "size": {
                "n_tables": len(tables),
                "median_bytes": float(np.median(sizes)) if sizes.size else 0.0,
                "p90_bytes": float(np.quantile(sizes, 0.9)) if sizes.size else 0.0,
                "max_bytes": float(sizes.max()) if sizes.size else 0.0,
                "share_over_budget": round(
                    float(np.mean([t["over_budget"] for t in tables])) if tables else 0.0, 4
                ),
                "k_counts": {
                    str(k): len(v) for k, v in sorted(_by(tables, "k").items(), key=_int_key)
                },
                "median_cols_over_budget": float(
                    np.median([t["n_cols"] for t in tables if t["over_budget"]])
                )
                if any(t["over_budget"] for t in tables)
                else 0.0,
            },
        }
    secs = np.array(result.sketch_seconds, dtype=np.float64)
    return {
        "per_config": per_config,
        "n_column_comparisons_per_config": len(result.columns) // max(1, len(configs())),
        "n_failed_pairs": len(result.failed),
        "sketch_seconds_per_table": {
            "n": int(secs.size),
            "median": round(float(np.median(secs)), 3) if secs.size else 0.0,
            "p90": round(float(np.quantile(secs, 0.9)), 3) if secs.size else 0.0,
            "max": round(float(secs.max()), 3) if secs.size else 0.0,
        },
    }


def _int_key(item: tuple[str, Any]) -> int:
    return int(item[0])


def merge(results: Sequence[GroupResult]) -> GroupResult:
    out = GroupResult()
    for r in results:
        out.columns.extend(r.columns)
        out.rows.extend(r.rows)
        out.tables.extend(r.tables)
        out.sketch_seconds.extend(r.sketch_seconds)
        out.failed.extend(r.failed)
    # A table can be built in two workers; count its sizes once.
    seen: set[tuple[str, str, int]] = set()
    unique_tables = []
    for t in sorted(out.tables, key=lambda t: (t["table"], t["design"], t["budget_kib"])):
        key = (t["table"], t["design"], t["budget_kib"])
        if key not in seen:
            seen.add(key)
            unique_tables.append(t)
    out.tables = unique_tables
    out.failed.sort()
    return out


def load_pairs(limit: int | None = None) -> list[PairRecipe]:
    pairs: list[PairRecipe] = []
    for split in SPLITS_USED:
        pairs.extend(load_split(MANIFEST_ROOT / MANIFEST_VERSION, split))
    pairs.sort(key=lambda p: p.pair_id)
    if limit is not None:
        # an evenly spaced, deterministic subset (pilot runs)
        step = max(1, len(pairs) // limit)
        pairs = pairs[::step][:limit]
    return pairs


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0] if __doc__ else None)
    parser.add_argument("--limit", type=int, default=None, help="pilot on this many pairs")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--name", default=RESULT_NAME, help="result file name")
    parser.add_argument("--no-write", action="store_true", help="print, do not write a result")
    parser.add_argument(
        "--max-minutes",
        type=float,
        default=None,
        help="stop starting new groups after this long; rerun to resume from checkpoints",
    )
    args = parser.parse_args(argv)

    configure_logging()
    settings = load_settings()
    pairs = load_pairs(args.limit)
    groups = group_pairs(pairs)
    checkpoint_dir = settings.data_cache_dir / "experiments" / args.name
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    jobs = [(g, checkpoint_dir) for g in groups]
    start = time.perf_counter()
    deadline = None if args.max_minutes is None else start + 60 * args.max_minutes
    parts: list[GroupResult] = []
    if args.workers <= 1:
        _init_worker(settings.index_salt)
        for job in jobs:
            if deadline is not None and time.perf_counter() > deadline:
                break
            parts.append(_run_group_in_worker(job))
    else:
        ctx = get_context("spawn")
        with ctx.Pool(
            args.workers, initializer=_init_worker, initargs=(settings.index_salt,)
        ) as pool:
            pending = [pool.apply_async(_run_group_in_worker, (job,)) for job in jobs]
            for i, res in enumerate(pending, 1):
                remaining = None if deadline is None else max(0.0, deadline - time.perf_counter())
                try:
                    parts.append(res.get(timeout=remaining))
                except PoolTimeout:
                    break
                log.info("group_done", extra={"done": i, "of": len(groups)})
    if len(parts) < len(groups):
        print(f"stopped early: {len(parts)} of {len(groups)} groups done; rerun to resume")
        return
    merged = merge(parts)
    payload = {
        "manifest": MANIFEST_VERSION,
        "splits": list(SPLITS_USED),
        "n_pairs": len(pairs),
        "n_groups": len(groups),
        "designs": {
            n: {
                "method": str(d.method),
                "resolutions": d.resolutions,
                "row_sampling": None if d.row_sampling is None else str(d.row_sampling),
                "row_rate": d.row_rate,
            }
            for n, d in DESIGNS.items()
        },
        "budgets_kib": list(BUDGETS_KIB),
        "row_map_min_truth": ROW_MAP_MIN_TRUTH,
        "wall_seconds": round(time.perf_counter() - start, 1),
        **aggregate(merged),
    }
    if args.no_write:
        print(json.dumps(payload, indent=2, sort_keys=True))
        return
    path = write_result(args.name, payload, seed=settings.seed)
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
