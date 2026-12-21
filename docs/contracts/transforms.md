# Contract: `datasetdna/align/transforms.py` (v1.0)

Owner writes the file. Tests: `tests/unit/test_transforms.py` and `tests/property/test_transforms_props.py`. They are skipped until the file exists; `make test-owner` runs them strictly. Brief: `docs/briefs/transforms.md`.

## 1. Purpose
Given one child column and one parent column, both as `ColumnSketch`, say what happened to the values on the way from parent to child.

Design choices (D-034):
- every detector returns a score in [0, 1];
- the best score wins if it clears a floor, otherwise the answer is `UNKNOWN`;
- every detector's score is kept as evidence, and becomes a Phase 4 feature;
- noise is not a separate outcome: a noisy column ends up as `UNKNOWN`.

The module reads sketches only, never raw values. It never reads column names.

## 2. Types and constants

### `class TransformKind(StrEnum)`
| Member | Value |
|---|---|
| `EXACT` | `"exact"` |
| `ROUNDED` | `"rounded"` |
| `SCALED` | `"scaled"` |
| `BINNED` | `"binned"` |
| `RECODED` | `"recoded"` |
| `UNKNOWN` | `"unknown"` |

### Constants
| Name | Value | Meaning |
|---|---|---|
| `SCORE_FLOOR` | `0.5` | Default floor a winning score must reach. |
| `ROUND_TOL` | `0.1` | How close a rounded level's containment must be to the best one to count as "as good" (section 4.2). |
| `ROUND_FIT_TOL` | `0.1` | How close to "child = parent" the quantile fit must be for the rounding fallback (section 4.2). |
| `IDENTITY_TOL` | `0.01` | A fit this close to "child = parent" is not scaling (section 4.3). |
| `MAX_BINS` | `50` | Most distinct codes a binned column may have. |
| `DETECTORS` | `(EXACT, ROUNDED, BINNED, RECODED, SCALED)` | The five detector kinds, in tie-break order (section 5). A `tuple[TransformKind, ...]`. |

### `@dataclass(frozen=True) class TransformResult`
| Field | Type | Meaning |
|---|---|---|
| `kind` | `TransformKind` | The outcome. |
| `score` | `float` | The winner's score. For `UNKNOWN`, the highest detector score (which is below the floor). |
| `scores` | `Mapping[TransformKind, float]` | Exactly the five `DETECTORS` kinds as keys, each with its score. `UNKNOWN` is never a key. |
| `step` | `float \| None` | `ROUNDED` only: the rounding step, or `None` if only the fallback fired. `None` for every other kind. |
| `factor` | `float \| None` | `SCALED` only: `a` in child ≈ a × parent + b. `None` otherwise. |
| `offset` | `float \| None` | `SCALED` only: `b`. `None` otherwise. |
| `n_bins` | `int \| None` | `BINNED` only: the child's `n_distinct`. `None` otherwise. |

## 3. Shared helpers (public)

### `containment(child: ValueSketch, parent: ValueSketch) -> float`
The estimated share of the child's distinct values found in the parent.
- If the two `method`s differ: raise `ValueError`.
- If the `k`s differ, cut the sketch with the bigger `k` down to the smaller `k`: keep its first `k` entries of `values`, keep its `n_distinct`, and set its `k`. (This is the prefix property from loop 3. It holds for both bottom-k and MinHash.)
- Then return `estimate_containment(child, parent)` from `column_sketch.py`.

### `quantile_fit(child_q, parent_q) -> tuple[float, float, float] | None`
Least-squares line through the points (parent_q[i], child_q[i]). Returns `(a, b, r2)`.
- Return `None` if either argument is `None`, the lengths differ, or the length is 0.
- With `p̄`, `c̄` the means: `Sxx = Σ(p−p̄)²`, `Syy = Σ(c−c̄)²`, `Sxy = Σ(p−p̄)(c−c̄)`.
- Return `None` if `Sxx == 0` or `Syy == 0` (a flat line says nothing).
- `a = Sxy / Sxx`, `b = c̄ − a·p̄`, `r2 = Sxy² / (Sxx·Syy)`, clipped to [0, 1].

### Null agreement
`null_agreement(child, parent) = 1 − |child.null_rate − parent.null_rate|`. The four non-exact detectors multiply their score by it. It does not need to be public.

## 4. The five detectors (public)
Each takes `(child: ColumnSketch, parent: ColumnSketch)`. Write `c_exact = score_exact(child, parent)`. "Numeric" means `kind == ColumnKind.NUMERIC`.

### 4.1 `score_exact(child, parent) -> float`
- `0.0` if either `exact.n_distinct == 0`.
- Otherwise `containment(child.exact, parent.exact)`.
- The kinds are not checked.

### 4.2 `score_rounded(child, parent) -> tuple[float, float | None]`
Returns `(score, step)`. `(0.0, None)` unless both columns are numeric.

**Level path.** For each `(step, vs)` in `parent.rounded`, `c_s = containment(child.exact, vs)`.
- Let `c_max` be the largest `c_s`. If `c_max − c_exact > 0`:
  - `step` = the **largest** step with `c_s ≥ c_max − ROUND_TOL`;
  - `score = (c_max − c_exact) × null_agreement`;
  - return `(score, step)`.
- The order of `parent.rounded` must not change the answer.

**Fallback** (no levels, or the level path gave nothing). It applies only when all of these hold:
- `child.decimals` and `parent.decimals` are both not `None`, and `child.decimals < parent.decimals`;
- `quantile_fit(child.quantiles, parent.quantiles)` is not `None`, and it gives `|a − 1| ≤ ROUND_FIT_TOL` and `|b| ≤ ROUND_FIT_TOL × (parent.quantiles[-1] − parent.quantiles[0])`.

Then the result is `(r2 × (1 − c_exact) × null_agreement, None)`. Otherwise it is `(0.0, None)`.

### 4.3 `score_scaled(child, parent) -> tuple[float, float | None, float | None]`
Returns `(score, a, b)`. `(0.0, None, None)` unless all of these hold:
- both columns are numeric;
- `child.n_distinct ≤ parent.n_distinct` (scaling cannot add values);
- `quantile_fit(child.quantiles, parent.quantiles)` is not `None`;
- the fit is **not** near-identity. Near-identity means both `|a − 1| ≤ IDENTITY_TOL` and `|b| ≤ IDENTITY_TOL × (parent.quantiles[-1] − parent.quantiles[0])`.

Then `score = r2 × (1 − c_exact) × null_agreement`, returned with `a` and `b`.

### 4.4 `score_binned(child, parent) -> tuple[float, int | None]`
Returns `(score, n_bins)`. `(0.0, None)` unless all of these hold:
- both columns are numeric;
- `child.decimals == 0`;
- `2 ≤ child.n_distinct ≤ MAX_BINS`;
- `parent.n_distinct ≥ 2 × child.n_distinct`;
- `child.quantiles` is non-empty, `min(child.quantiles) ≥ 0`, and `max(child.quantiles) ≤ child.n_distinct − 1` (codes run 0, 1, 2, …).

Then `score = (1 − c_exact) × null_agreement`, with `n_bins = child.n_distinct`.

### 4.5 `score_recoded(child, parent) -> float`
`0.0` unless all of these hold:
- `parent.kind` is `CATEGORICAL`, `TEXT` or `BOOLEAN` (the child may be any kind: integer encoding makes it numeric);
- `parent.n_distinct ≥ 2`;
- `1 ≤ child.n_distinct ≤ parent.n_distinct` (a sample may lose a category, never gain one).

Then `score = (1 − c_exact) × (child.n_distinct / parent.n_distinct) × null_agreement`.

## 5. `detect_transform(child, parent, *, floor: float = SCORE_FLOOR) -> TransformResult`
1. `floor` must satisfy `0 < floor ≤ 1`, else raise `ValueError`.
2. Run all five detectors.
3. The winner is the kind with the highest score. On an exact tie, the earlier kind in `DETECTORS` wins.
4. If the winner's score is `≥ floor`, return it with its own parameters (section 2). The other parameter fields are `None`.
5. Otherwise return `UNKNOWN`, with `score` = the highest detector score and every parameter field `None`.

`scores` always holds all five detector scores, whatever the outcome.

## 6. Errors
| Case | Raises |
|---|---|
| `floor` outside (0, 1] | `ValueError` |
| Child and parent exact sketches with different `method` (or a rounded level whose method differs from the child's exact sketch) | `ValueError` |

A missing piece (no quantiles, no rounded levels, `decimals` is `None`) is never an error. That detector scores 0.

## 7. Invariants (property-tested)
- Every score is in [0, 1]. `scores` has exactly the five `DETECTORS` keys.
- `kind == UNKNOWN` exactly when `max(scores.values()) < floor`.
- If `kind != UNKNOWN`, then `score == scores[kind] == max(scores.values())`.
- Parameter fields are `None` except the one(s) for `kind`.
- A column against itself (with `exact.n_distinct > 0`) is `EXACT` with score 1.0.
- Shuffling `parent.rounded` does not change the result.
- Same inputs, same result (no randomness).
- Inputs are never modified.

## 8. Known limits (to be measured in the Phase 3 detection experiment)
- If the parent is integers and the child rounds them to 10, or bins them into codes the parent also contains, `c_exact` is high and the answer is `EXACT`.
- A shape match is not proof. Two unrelated columns with the same shape can score high on `SCALED`. Which columns are compared is the matcher's job (loop 7), and Phase 4 weighs the evidence.
- At 32 KiB most rounded levels are dropped (Phase 2). Then rounding is found only by the fallback, without a step.
