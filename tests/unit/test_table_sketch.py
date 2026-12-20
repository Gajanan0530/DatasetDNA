"""Contract tests for datasetdna/fingerprint/table_sketch.py (OWNER).

See docs/contracts/table_sketch.md. Skipped until the owner creates the module
(`make test-owner` runs them strictly).
"""

from __future__ import annotations

import dataclasses
from typing import Any

import numpy as np
import pandas as pd
import pytest

from tests.golden.generate import build_golden
from tests.owner import import_owner_module

pytestmark = pytest.mark.owner_pending
ts = import_owner_module("datasetdna.fingerprint.table_sketch")
rs = import_owner_module("datasetdna.fingerprint.row_sketch")
cs = import_owner_module("datasetdna.fingerprint.column_sketch")
canon = import_owner_module("datasetdna.canonical.canonicalize")

SALT = "datasetdna-test-salt"


def golden_tables() -> dict[str, Any]:
    g = build_golden()
    return {name: canon.canonicalize(df) for name, df in g.tables.items()}


def build_step(table: Any, settings: Any, step: tuple[int, int, int]) -> tuple[Any, Any, int]:
    """The candidate for one shrink step, built from the lower-level functions."""
    k, max_levels, max_rows = step
    infos = {c.name: c for c in table.columns}
    columns = tuple(
        cs.sketch_column(
            table.data[name],
            infos[name],
            salt=SALT,
            method=settings.method,
            k=k,
            resolutions=settings.resolutions,
            max_levels=max_levels,
        )
        for name in table.data.columns
    )
    rows = (
        None
        if settings.row_sampling is None
        else rs.sketch_rows(
            table,
            salt=SALT,
            sampling=settings.row_sampling,
            rate=settings.row_rate,
            max_rows=max_rows,
        )
    )
    size = ts.TABLE_OVERHEAD_BYTES + sum(c.size_bytes() for c in columns)
    size += rows.size_bytes() if rows is not None else 0
    return columns, rows, size


# ----------------------------------------------------------------------------- constants


def test_constants_and_steps() -> None:
    assert ts.DEFAULT_BUDGET_BYTES == 32 * 1024
    assert ts.TABLE_OVERHEAD_BYTES == 128
    assert ts.SHRINK_STEPS == (
        (128, 12, 256),
        (64, 12, 256),
        (32, 12, 256),
        (16, 12, 256),
        (16, 6, 256),
        (16, 3, 256),
        (16, 0, 256),
        (16, 0, 128),
        (16, 0, 64),
        (16, 0, 32),
        (16, 0, 0),
        (8, 0, 0),
    )


def test_settings_defaults_and_presets() -> None:
    s = ts.FingerprintSettings()
    assert s.method == cs.SketchMethod.BOTTOMK and s.resolutions is True
    assert s.row_sampling == rs.RowSampling.BOTTOM and s.row_rate == rs.DEFAULT_ROW_RATE
    assert s.budget_bytes == ts.DEFAULT_BUDGET_BYTES
    assert (
        ts.FingerprintSettings(method=cs.SketchMethod.MINHASH, resolutions=False, row_sampling=None)
        == ts.D1
    )
    assert (
        ts.FingerprintSettings(
            method=cs.SketchMethod.MINHASH, resolutions=True, row_sampling=rs.RowSampling.RATE
        )
        == ts.D2
    )
    assert (
        ts.FingerprintSettings(
            method=cs.SketchMethod.BOTTOMK, resolutions=True, row_sampling=rs.RowSampling.BOTTOM
        )
        == ts.D3
    )
    with pytest.raises(dataclasses.FrozenInstanceError):
        s.budget_bytes = 1


# ----------------------------------------------------------------------------- sketch_table


@pytest.mark.parametrize("preset", ["D1", "D2", "D3"])
@pytest.mark.parametrize("budget", [8 * 1024, 32 * 1024, 128 * 1024])
def test_picks_the_first_step_that_fits(preset: str, budget: int) -> None:
    table = golden_tables()["A"]
    settings = dataclasses.replace(getattr(ts, preset), budget_bytes=budget)
    sk = ts.sketch_table(table, salt=SALT, settings=settings)
    for i, step in enumerate(ts.SHRINK_STEPS):
        columns, rows, size = build_step(table, settings, step)
        if size <= budget or i == len(ts.SHRINK_STEPS) - 1:
            assert (sk.k, sk.max_levels, sk.max_rows) == step
            assert sk.columns == columns and sk.rows == rows
            assert sk.size_bytes() == size
            assert sk.over_budget is (size > budget)
            break


def test_fields() -> None:
    tables = golden_tables()
    sk = ts.sketch_table(tables["B"], salt=SALT)
    assert sk.n_rows == 600
    assert [c.name for c in sk.columns] == list(tables["B"].data.columns)
    assert sk.dropped == ("row_id",)
    assert sk.settings == ts.FingerprintSettings()
    assert sk.rows is not None and sk.rows.columns == tuple(tables["B"].data.columns)
    assert sk.column("income").name == "income"
    with pytest.raises(KeyError):
        sk.column("row_id")


def test_d1_has_no_rows_and_no_rounding() -> None:
    sk = ts.sketch_table(golden_tables()["A"], salt=SALT, settings=ts.D1)
    assert sk.rows is None
    assert all(c.rounded == () for c in sk.columns)
    assert all(c.exact.method == cs.SketchMethod.MINHASH for c in sk.columns)


def test_huge_budget_uses_first_step() -> None:
    settings = ts.FingerprintSettings(budget_bytes=10**9)
    sk = ts.sketch_table(golden_tables()["A"], salt=SALT, settings=settings)
    assert (sk.k, sk.max_levels, sk.max_rows) == ts.SHRINK_STEPS[0]
    assert sk.over_budget is False and ts.fits_budget(sk)


def test_tiny_budget_is_flagged_and_keeps_every_column() -> None:
    table = golden_tables()["A"]
    sk = ts.sketch_table(table, salt=SALT, settings=ts.FingerprintSettings(budget_bytes=100))
    assert sk.over_budget is True and not ts.fits_budget(sk)
    assert (sk.k, sk.max_levels, sk.max_rows) == ts.SHRINK_STEPS[-1]
    assert [c.name for c in sk.columns] == list(table.data.columns)


def test_wide_table_is_flagged_not_cut() -> None:
    rng = np.random.default_rng(0)
    df = pd.DataFrame({f"c{i}": rng.normal(0, 1, 200).round(3) for i in range(120)})
    table = canon.canonicalize(df)
    sk = ts.sketch_table(table, salt=SALT)
    assert len(sk.columns) == 120
    assert sk.over_budget is True and sk.k == 8


def test_budget_must_be_positive() -> None:
    with pytest.raises(ValueError):
        ts.sketch_table(
            golden_tables()["A"], salt=SALT, settings=ts.FingerprintSettings(budget_bytes=0)
        )


def test_deterministic_and_one_way() -> None:
    table = golden_tables()["A"]
    a = ts.sketch_table(table, salt=SALT)
    b = ts.sketch_table(table, salt=SALT)
    assert a == b
    dump = repr(a)
    for city in pd.unique(build_golden().tables["A"]["city"]):
        assert str(city) not in dump


# ----------------------------------------------------------------------------- golden example


def test_golden_d3() -> None:
    tables = golden_tables()
    sk = {name: ts.sketch_table(t, salt=SALT, settings=ts.D3) for name, t in tables.items()}
    assert all(ts.fits_budget(s) and not s.over_budget for s in sk.values())
    a_income = dict(sk["A"].column("income").rounded)
    b_exact = sk["B"].column("income").exact
    d_exact = sk["D"].column("income").exact
    assert cs.estimate_containment(b_exact, a_income[1000.0]) == 1.0
    assert cs.estimate_containment(d_exact, a_income[500.0]) == 1.0
