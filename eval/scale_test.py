"""Phase 3 scale test (spec: golden example, scale test).

Adds N unrelated generated tables to an index that holds the golden tables A to E,
then checks that the true parent A is still among the top K suspects of B and of D.

The generated tables are deliberately plausible: integer columns in age-like and
count-like ranges, 0/1 flags, money-like amounts and small category sets. That is
harder than pure noise, because a child's low-cardinality columns are contained in
many such columns by chance.

Reported, to `results/phase3_scale_test.json`, for each N:
- the rank of A for B and for D (K = 10 is the candidate budget);
- how many tables got any score for each query;
- the comparisons avoided: 1 - K / (N_tables - 1);
- the time to sketch, to index, and per query.
"""

from __future__ import annotations

import argparse
import json
import time
from collections.abc import Sequence
from typing import Any

import numpy as np
import pandas as pd

from datasetdna.canonical.canonicalize import canonicalize
from datasetdna.fingerprint.settings import chosen_settings
from datasetdna.fingerprint.table_sketch import TableSketch, sketch_table
from datasetdna.index.lsh import CandidateIndex
from datasetdna.logging import configure_logging
from datasetdna.results import write_result
from eval.phase3_corpus import reuse_value_hashing
from tests.golden.generate import build_golden

RESULT_NAME = "phase3_scale_test"
SALT = "datasetdna-golden-salt"
SEED = 20261221
K = 10
SIZES = (1_000, 10_000)
CATEGORY_POOL = tuple(f"cat_{i:03d}" for i in range(400))


def _column(rng: np.random.Generator, n: int) -> pd.Series:
    kind = rng.integers(0, 6)
    if kind == 0:  # age-like or count-like integers
        lo = int(rng.integers(0, 40))
        return pd.Series(rng.integers(lo, lo + int(rng.integers(10, 90)), n))
    if kind == 1:  # 0/1 flag
        return pd.Series(rng.integers(0, 2, n))
    if kind == 2:  # money-like positive integers
        return pd.Series(np.round(rng.lognormal(10, 0.6, n)).astype(np.int64))
    if kind == 3:  # continuous measurement
        return pd.Series(rng.normal(rng.uniform(-50, 50), rng.uniform(1, 20), n).round(2))
    if kind == 4:  # small category set
        k = int(rng.integers(3, 30))
        cats = rng.choice(CATEGORY_POOL, size=k, replace=False)
        return pd.Series(rng.choice(cats, n), dtype="string")
    return pd.Series(rng.integers(0, 10_000, n))  # id-like


def generated_table(seed: int) -> pd.DataFrame:
    """One unrelated table, fully determined by ``seed``."""
    rng = np.random.default_rng(seed)
    n = int(rng.integers(100, 2_000))
    n_cols = int(rng.integers(3, 10))
    return pd.DataFrame({f"g{j}": _column(rng, n) for j in range(n_cols)})


def _sketch(df: pd.DataFrame) -> TableSketch:
    return sketch_table(canonicalize(df), salt=SALT, settings=chosen_settings())


def _rank(
    index: CandidateIndex, query: TableSketch, me: str, target: str
) -> tuple[int | None, int]:
    suspects = index.query(query, len(index), exclude=[me])
    rank = next((i for i, s in enumerate(suspects, 1) if s.table_id == target), None)
    return rank, len(suspects)


def run_scale(n_generated: int, seed: int = SEED) -> dict[str, Any]:
    """Build the index with the golden tables plus ``n_generated`` unrelated tables."""
    golden = build_golden()
    t0 = time.perf_counter()
    sketches = {name: _sketch(df) for name, df in golden.tables.items()}
    seeds = np.random.default_rng(seed).integers(0, 2**63 - 1, n_generated)
    with reuse_value_hashing():  # memoized hashing; sketches are unchanged (tested)
        for i, s in enumerate(seeds):
            sketches[f"gen{i:05d}"] = _sketch(generated_table(int(s)))
    sketch_seconds = time.perf_counter() - t0

    t0 = time.perf_counter()
    index = CandidateIndex()
    for name, sk in sketches.items():
        index.add(name, sk)
    index_seconds = time.perf_counter() - t0

    out: dict[str, Any] = {"n_generated": n_generated, "n_tables": len(index), "K": K}
    query_seconds = []
    for child in ("B", "D"):
        t0 = time.perf_counter()
        rank, scored = _rank(index, sketches[child], child, "A")
        query_seconds.append(time.perf_counter() - t0)
        out[f"A_rank_for_{child}"] = rank
        out[f"A_found_for_{child}"] = rank is not None and rank <= K
        out[f"tables_scored_for_{child}"] = scored
    out["comparisons_avoided"] = round(1 - K / (len(index) - 1), 4)
    out["seconds"] = {
        "sketch_all": round(sketch_seconds, 2),
        "index_all": round(index_seconds, 2),
        "query_max": round(max(query_seconds), 4),
    }
    return out


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0] if __doc__ else None)
    parser.add_argument("--sizes", type=int, nargs="+", default=list(SIZES))
    parser.add_argument("--no-write", action="store_true")
    args = parser.parse_args(argv)
    configure_logging()
    result = {"seed": SEED, "runs": [run_scale(n) for n in args.sizes]}
    if args.no_write:
        print(json.dumps(result, indent=2, sort_keys=True))
    else:
        print(write_result(RESULT_NAME, result, seed=SEED))


if __name__ == "__main__":
    main()
