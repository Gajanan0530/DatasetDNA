# Contract: `datasetdna/fingerprint/table_sketch.py` (v1.1)

Owner writes the file. Tests: `tests/unit/test_table_sketch.py` and `tests/property/test_table_sketch_props.py` (skipped until the file exists; `make test-owner` runs them strictly). Brief: `docs/briefs/row_and_table_sketch.md`.

## 1. Purpose
Build one table's whole fingerprint: a column sketch for every kept column, plus an optional row sketch, within a size budget. This module is the one place that enforces the budget (D-027). When the table doesn't fit, it shrinks in a fixed order, and flags the table if it still doesn't fit (D-029). The experiment's three designs, D1, D2 and D3, are three `FingerprintSettings` values (D-023).

## 2. Constants and types
| Name | Value | Meaning |
|---|---|---|
| `DEFAULT_BUDGET_BYTES` | `32 * 1024` | D-025. |
| `TABLE_OVERHEAD_BYTES` | `128` | Fixed size counted per table sketch. |
| `SHRINK_STEPS` | see below | `(k, max_levels, max_rows)` tried in order. |

```
SHRINK_STEPS = (
    (128, 12, 256), (64, 12, 256), (32, 12, 256), (16, 12, 256),
    (16, 6, 256), (16, 3, 256), (16, 0, 256),
    (16, 0, 128), (16, 0, 64), (16, 0, 32), (16, 0, 0),
    (8, 0, 0),
)
```

### `@dataclass(frozen=True) class FingerprintSettings`
| Field | Type | Default | Meaning |
|---|---|---|---|
| `method` | `SketchMethod` | `BOTTOMK` | Value-set sketch for every column. |
| `resolutions` | `bool` | `True` | Rounded levels for NUMERIC columns. |
| `row_sampling` | `RowSampling \| None` | `RowSampling.BOTTOM` | `None` means no row sketch. |
| `row_rate` | `float` | `DEFAULT_ROW_RATE` | Used when `row_sampling` is RATE. |
| `budget_bytes` | `int` | `DEFAULT_BUDGET_BYTES` | The budget. |

Module-level presets, exactly:
- `D1 = FingerprintSettings(method=MINHASH, resolutions=False, row_sampling=None)`
- `D2 = FingerprintSettings(method=MINHASH, resolutions=True, row_sampling=RowSampling.RATE)`
- `D3 = FingerprintSettings(method=BOTTOMK, resolutions=True, row_sampling=RowSampling.BOTTOM)`

### `@dataclass(frozen=True) class TableSketch`
| Field | Type | Meaning |
|---|---|---|
| `n_rows` | `int` | `table.n_rows`. |
| `columns` | `tuple[ColumnSketch, ...]` | One per kept column, in `table.data` order. |
| `dropped` | `tuple[str, ...]` | Names of the columns `canonicalize` dropped, in input order. |
| `rows` | `RowSketch \| None` | `None` when `row_sampling` is `None`. |
| `settings` | `FingerprintSettings` | The settings passed in. |
| `k` | `int` | The `k` of the chosen shrink step. |
| `max_levels` | `int` | The `max_levels` of the chosen step. |
| `max_rows` | `int` | The `max_rows` of the chosen step. |
| `over_budget` | `bool` | True when even the last step didn't fit. |

Method `size_bytes() -> int` = `TABLE_OVERHEAD_BYTES + sum(c.size_bytes() for c in columns) + (rows.size_bytes() if rows else 0)`.

Method `column(name: str) -> ColumnSketch`: the sketch with that name. Raises `KeyError` if there is none.

## 3. Functions

### `sketch_table(table: CanonicalTable, *, salt: str, settings: FingerprintSettings | None = None) -> TableSketch`
`settings=None` means `FingerprintSettings()`.
1. Raise `ValueError` if `settings.budget_bytes < 1`.
2. For each `(k, max_levels, max_rows)` in `SHRINK_STEPS`, in order, build the candidate:
   - each kept column: `sketch_column(table.data[name], info, salt=salt, method=settings.method, k=k, resolutions=settings.resolutions, max_levels=max_levels)`;
   - rows: `None` if `settings.row_sampling` is `None`, else `sketch_rows(table, salt=salt, sampling=settings.row_sampling, rate=settings.row_rate, max_rows=max_rows)`.
3. Return the first candidate with `size_bytes() <= settings.budget_bytes`, with `over_budget = False`.
4. If no step fits, return the last step's candidate with `over_budget = True`. No column is ever dropped.

You don't have to rebuild everything at each step. Only the result must equal what the steps above give. The prefix properties of loop 3 (a smaller MinHash or bottom-k is a prefix of a larger one; ladders are finest-first) can help.

### `fits_budget(sketch: TableSketch) -> bool`
`sketch.size_bytes() <= sketch.settings.budget_bytes`.

## 4. Invariants (all tested)
1. **Budget met or flagged:** `fits_budget(s) != s.over_budget`.
2. **Biggest step that fits:** the chosen step is the first in `SHRINK_STEPS` that fits. For the steps before it, the candidate was over the budget.
3. **No column dropped:** one column sketch per kept column, always.
4. **Row-order and column-order free per column:** shuffling rows gives an equal `TableSketch`. Shuffling columns changes only the order of `columns` and `rows.columns`.
5. **Deterministic.**
6. **Presets:** `D1`, `D2` and `D3` hold exactly the settings above.
7. **One-way:** no raw text value appears anywhere in a table sketch.
8. **Golden example, with `D3`:** A, B, C, D and E each fit 32 KiB. B's `income` is fully contained in A's `income` at step 1,000, and D's at step 500.

## Revisions
- **v1.1 (2026-12-20):** the `settings` default is written `None`, meaning `FingerprintSettings()`, as the owner's code does. This avoids building a default object in the function signature. Behaviour is unchanged.
