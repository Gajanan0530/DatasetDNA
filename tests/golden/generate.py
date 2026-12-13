"""Golden example: five small tables with known lineage (spec: <golden_example>).

Tables are built in memory from fixed seeds. Nothing here is written to disk
unless ``--write-truth`` is given, and data files are never committed.

    A (root, 2019)      1,000 rows: age, income, city (20 categories), bought
    B (2022)            600-row sample of A, income rounded to 1,000, city dropped,
                        unique row_id added, rows and columns shuffled
    D (2021)            a different 400-row sample of A, income rounded to 500
    C (false friend)    A's column names, independently generated values
    E (unrelated)       a different schema

This file is plain numpy/pandas on purpose: it must not depend on any OWNER module.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

GOLDEN_SEED = 20260101
N_A = 1_000
N_B = 600
N_D = 400
N_CITIES = 20
CITIES = [f"city_{i:02d}" for i in range(N_CITIES)]


@dataclass(frozen=True)
class GoldenExample:
    tables: dict[str, pd.DataFrame]
    upload_year: dict[str, int]
    # Positional row indices of A that B and D were sampled from (ground truth only).
    b_source_rows: np.ndarray
    d_source_rows: np.ndarray
    truth: dict[str, Any] = field(default_factory=dict)


def _base_like_a(rng: np.random.Generator, n: int) -> pd.DataFrame:
    age = rng.integers(18, 91, size=n)
    # Positive integer incomes with a realistic right skew, in roughly 8k..400k.
    income = np.clip(np.round(rng.lognormal(mean=10.8, sigma=0.6, size=n)), 1, None).astype(
        np.int64
    )
    city = rng.choice(CITIES, size=n)
    # Purchase depends weakly on income and age so the target is not pure noise.
    logit = -1.0 + 0.00001 * (income - 50_000) + 0.01 * (age - 45)
    bought = (rng.random(n) < 1.0 / (1.0 + np.exp(-logit))).astype(np.int64)
    return pd.DataFrame(
        {
            "age": age.astype(np.int64),
            "income": income,
            "city": pd.Series(city, dtype="string"),
            "bought": bought,
        }
    )


def _round_to(values: pd.Series, step: int) -> pd.Series:
    # Round half away from zero so results do not depend on numpy's banker's rounding.
    arr = values.to_numpy(dtype=np.float64)
    rounded = np.sign(arr) * np.floor(np.abs(arr) / step + 0.5) * step
    return pd.Series(rounded.astype(np.int64), index=values.index, name=values.name)


def build_golden(seed: int = GOLDEN_SEED) -> GoldenExample:
    """Build the five golden tables. Same seed, same tables, on every platform."""
    root = np.random.default_rng(seed)
    rng_a, rng_b, rng_c, rng_d, rng_e = (np.random.default_rng(s) for s in root.spawn(5))

    a = _base_like_a(rng_a, N_A)

    # B: sample, round income to 1,000, drop city, add row_id, shuffle rows and columns.
    b_rows = np.sort(rng_b.choice(N_A, size=N_B, replace=False))
    b = a.iloc[b_rows].copy()
    b["income"] = _round_to(b["income"], 1_000)
    b = b.drop(columns=["city"])
    b["row_id"] = rng_b.choice(np.arange(10_000_000, 99_999_999), size=N_B, replace=False)
    b = b.iloc[rng_b.permutation(N_B)]
    b = b[list(rng_b.permutation(b.columns.to_numpy()))].reset_index(drop=True)
    b_source = b_rows  # set of A rows that B contains (order lost by the shuffle)

    # D: an independent sample, round income to 500, keep every column.
    d_rows = np.sort(rng_d.choice(N_A, size=N_D, replace=False))
    d = a.iloc[d_rows].copy()
    d["income"] = _round_to(d["income"], 500)
    d = d.reset_index(drop=True)

    # C: same column names as A, values generated independently.
    c = _base_like_a(rng_c, N_A)

    # E: different schema entirely.
    n_e = 800
    e = pd.DataFrame(
        {
            "sepal_mm": rng_e.normal(58, 8, n_e).round(1),
            "petal_mm": rng_e.normal(37, 17, n_e).round(1),
            "station": pd.Series(rng_e.choice(["north", "south", "east"], n_e), dtype="string"),
            "temperature_c": rng_e.normal(14, 6, n_e).round(2),
            "flag": rng_e.integers(0, 2, n_e).astype(np.int64),
        }
    )

    overlap = int(np.intersect1d(b_source, d_rows).size)
    truth: dict[str, Any] = {
        "seed": seed,
        "edges": [
            {
                "parent": "A",
                "child": "B",
                "type": "PARENT_OF",
                "labels": ["ROW_SUBSET", "COLUMN_SUBSET", "NUMERIC_TRANSFORM"],
                "transforms": {"income": {"kind": "round", "step": 1_000}},
                "dropped_columns": ["city"],
                "added_columns": ["row_id"],
            },
            {
                "parent": "A",
                "child": "D",
                "type": "PARENT_OF",
                "labels": ["ROW_SUBSET", "NUMERIC_TRANSFORM"],
                "transforms": {"income": {"kind": "round", "step": 500}},
                "dropped_columns": [],
                "added_columns": [],
            },
            {"a": "B", "b": "D", "type": "SIBLING", "shared_parent": "A"},
        ],
        "no_edge_with": {"C": ["A", "B", "D", "E"], "E": ["A", "B", "C", "D"]},
        "root": "A",
        "b_d_row_overlap": overlap,
        "sizes": {"A": N_A, "B": N_B, "C": N_A, "D": N_D, "E": n_e},
    }

    return GoldenExample(
        tables={"A": a, "B": b, "C": c, "D": d, "E": e},
        upload_year={"A": 2019, "B": 2022, "C": 2020, "D": 2021, "E": 2018},
        b_source_rows=b_source,
        d_source_rows=d_rows,
        truth=truth,
    )


def table_digest(df: pd.DataFrame) -> str:
    """Stable SHA-256 of a table's contents, used only to check determinism."""
    h = hashlib.sha256()
    h.update("|".join(map(str, df.columns)).encode())
    h.update(pd.util.hash_pandas_object(df, index=False).to_numpy().tobytes())
    return h.hexdigest()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="build twice and compare digests")
    parser.add_argument("--write-truth", type=Path, help="write the ground-truth JSON (no data)")
    args = parser.parse_args(argv)

    g = build_golden()
    digests = {k: table_digest(v) for k, v in g.tables.items()}
    if args.check:
        again = {k: table_digest(v) for k, v in build_golden().tables.items()}
        if again != digests:
            print("golden example is NOT deterministic")
            return 1
    print(json.dumps({"digests": digests, "b_d_row_overlap": g.truth["b_d_row_overlap"]}, indent=2))
    if args.write_truth:
        args.write_truth.write_text(json.dumps(g.truth, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
