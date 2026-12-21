# Contract: `datasetdna/align/column_matcher.py` (v1.0)

Owner writes the file. Tests: `tests/unit/test_column_matcher.py` and `tests/property/test_column_matcher_props.py`. They are skipped until the file exists; `make test-owner` runs them strictly. Brief: `docs/briefs/column_matcher.md`.

## 1. Purpose
Line up the columns of a child table with the columns of a suspect parent table. The result has three parts:
- one-to-one pairs, each with its loop 6 transform;
- child columns with no partner ("new");
- parent columns with no partner ("dropped").

Design choices (D-035):
- the pair score is the loop 6 score, weighted by how strong the evidence is;
- the assignment is solved by `scipy.optimize.linear_sum_assignment`, which maximizes the total pair score.

Sketches only. A column name never changes a score or a match. Names only order columns whose sketches are identical in every other way (section 4, step 3), and they order the output.

## 2. Types and constants

### Constants
| Name | Value | Meaning |
|---|---|---|
| `MATCH_FLOOR` | `0.5` | Default lowest weighted pair score that counts as a match. |
| `EVIDENCE_WEIGHT` | `{EXACT: 1.0, ROUNDED: 1.0, BINNED: 1.0, RECODED: 0.8, SCALED: 0.8}` | A `Mapping[TransformKind, float]`. Value evidence counts fully; shape-only (scaled) and count-only (recoded) evidence counts less. `UNKNOWN` is not a key. |

### `@dataclass(frozen=True) class ColumnPair`
| Field | Type | Meaning |
|---|---|---|
| `child` | `str` | Child column name. |
| `parent` | `str` | Parent column name. |
| `score` | `float` | The weighted pair score (section 3). At least the floor. |
| `transform` | `TransformResult` | The loop 6 result for this pair. Its kind is never `UNKNOWN`. |

### `@dataclass(frozen=True) class Alignment`
| Field | Type | Meaning |
|---|---|---|
| `pairs` | `tuple[ColumnPair, ...]` | Matched pairs, sorted by child name. |
| `new` | `tuple[str, ...]` | Child columns with no partner, sorted. |
| `dropped` | `tuple[str, ...]` | Parent columns with no partner, sorted. |

## 3. `pair_score(child: ColumnSketch, parent: ColumnSketch) -> tuple[float, TransformResult]`
1. `res = detect_transform(child, parent)` (default floor).
2. If `res.kind == UNKNOWN`, the score is `0.0`.
3. Otherwise the score is `res.score × EVIDENCE_WEIGHT[res.kind]`.
4. Return `(score, res)`.

## 4. `match_columns(child: TableSketch, parent: TableSketch, *, floor: float = MATCH_FLOOR) -> Alignment`
1. `floor` must satisfy `0 < floor ≤ 1`, else raise `ValueError`.
2. If two columns in the same table share a name, raise `ValueError`.
3. **Canonical order.** Sort each table's columns by the key `(content_key(col), col.name)`, where `content_key(col) = repr(dataclasses.replace(col, name=""))`. The input column order then cannot change the answer. The name decides only between sketches that are otherwise identical.
4. **Score matrix.** `S[i][j]` is the `pair_score` of child column `i` and parent column `j`, in canonical order. Any cell below `floor` becomes `0.0` **before** solving, so a weak pair can never push out a strong one.
5. **Solve.** If both tables have at least one column, run `linear_sum_assignment(S, maximize=True)`. Keep the assigned cells with `S[i][j] > 0`. The other assigned cells are undone.
6. Child columns not kept go to `new`. Parent columns not kept go to `dropped`.
7. Build the `Alignment` with the sort orders of section 2.

A table with no columns gives an empty `pairs`, with every column of the other table in `new` or `dropped`. It is not an error.

**Speed (optional).** You may skip computing a cell only when its score is certain to be `0.0`. The result must be the same as computing every cell.

## 5. Errors
| Case | Raises |
|---|---|
| `floor` outside (0, 1] | `ValueError` |
| Duplicate column name within one table | `ValueError` |
| Sketch methods differ between the tables | `ValueError` (from loop 6) |

## 6. Invariants (property-tested)
- Every child column name appears exactly once across `pairs` and `new`. Every parent column name appears exactly once across `pairs` and `dropped`.
- Every pair score is at least `floor` and equals `pair_score(...)[0]` for that pair.
- **Optimal:** the sum of pair scores equals the best total over all one-to-one assignments of the floored matrix (checked by brute force on small tables).
- Shuffling the column order of either table does not change the `Alignment`.
- Renaming columns does not change which sketches are paired, as long as no two columns in a table have identical sketches.
- A table against itself, when its columns share no values with each other, pairs every column with itself as `EXACT` at score 1.0.
- Same inputs, same result. Inputs are never modified.

## 7. Known limits (measured in the Phase 3 detection experiment)
- One-hot encoding turns one parent column into several child columns. One-to-one matching keeps at most one of them, and the rest come out as new.
- Two unrelated numeric columns with the same shape can still pair as `SCALED` (weighted 0.8) when nothing better is on offer.
- The matrix needs one `detect_transform` call per cell. Wide tables (hundreds of columns) cost tens of thousands of calls. The scale test will report the time.
