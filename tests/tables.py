"""Small, seeded test tables. Built in memory; never written to disk."""

from __future__ import annotations

import numpy as np
import pandas as pd

CITIES = ["Paris", "München", "São Paulo", "東京", "Lagos"]


def make_table(n: int = 200, seed: int = 0) -> pd.DataFrame:
    """A mixed-type table with NaN, pd.NA and Unicode values.

    Columns: age (int64), income (float64 with NaN), city (string with NA, 5 categories),
    score (float64), label (int64 target, 4 classes).
    """
    rng = np.random.default_rng(seed)
    df = pd.DataFrame(
        {
            "age": rng.integers(18, 90, n).astype(np.int64),
            "income": rng.lognormal(10.5, 0.5, n).round(2),
            "city": pd.Series(rng.choice(CITIES, n), dtype="string"),
            "score": rng.normal(0.0, 1.0, n),
            "label": rng.choice(np.array([0, 1, 2, 3]), n).astype(np.int64),
        }
    )
    df.loc[rng.choice(n, max(1, n // 20), replace=False), "income"] = np.nan
    df.loc[rng.choice(n, max(1, n // 40), replace=False), "city"] = pd.NA
    return df


def rng(seed: int = 0) -> np.random.Generator:
    return np.random.default_rng(seed)
