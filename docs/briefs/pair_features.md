# Brief: pair features (`datasetdna/features/pair_features.py`)

Phase 4, module loop 8. Owner writes the file. Contract: `docs/contracts/pair_features.md` (after the design choices below).

## What it does, in plain words
The models in loops 9 and 10 can't read sketches. They read a row of numbers. This module turns two table sketches and their column alignments into that row: a fixed list of named numbers ("features"), the same list for every pair.

Inputs, all from earlier phases:
- two `TableSketch`es, `a` and `b`;
- `match_columns(b, a)` (b's columns lined up with a's, as if a were the parent) and `match_columns(a, b)` (the other way round).

Output: one number per feature name, always in the same order. A feature that can't be computed (for example row overlap when a sketch kept no rows) is missing, not zero, because "zero overlap" and "unknown" mean different things.

The features come in **groups**. The groups are used later for ablations (switch a group off and see what the model loses):
- **value**: how much of one table's column values sit inside the other's (containment), summarized over the aligned columns;
- **alignment**: how the columns lined up: shares of exact, rounded, binned, recoded, scaled and unknown pairs, and of new and dropped columns; the mean pair score;
- **rows**: row-sketch containment, both ways;
- **shape**: row counts, column counts and their ratios; gaps in null rates; distinct-count ratios; precision loss (fewer decimal places in one table);
- **names**: how many column names the two tables share. Kept in its own group so it can be switched off, because a renamed child and a false friend both fool names.

Everything comes from sketches. No raw values, no dataset names, no dates (D-039).

## Why both directions matter
Most lineage clues are lopsided. A child sampled from its parent sits **inside** the parent, but the parent does not sit inside the child. A rounded child has **fewer** decimals than its parent, not more. So the same measurement taken a→b and b→a tells the direction model which way the arrow points. A feature that only says "these overlap a lot" can't.

## Everyday analogy
A doctor's form for two patients who might be related. The form has the same boxes every time (height, blood group, shared surname...). The boxes are filled in from the two patients' records, never from guesswork. If a test wasn't done, the box says "not done", not "0".

## Terms, one line each
- **Feature:** one named number that describes the pair.
- **Containment of X in Y:** the share of X's distinct values that also appear in Y (from the sketches, Phase 2).
- **Asymmetric feature:** a feature whose a→b value differs from its b→a value. These carry the direction signal.
- **Missing (NaN):** XGBoost handles missing values natively; it learns which way to send them.
- **Ablation:** retraining without one feature group, to measure what that group adds.

## Design choices (owner decides before the contract)
**A. How are the two directions laid out?**
1. **Two blocks plus differences.** Compute every directional feature as `ab_*` and `ba_*`, then add `diff_* = ab_* − ba_*` for the key ones. Each pair's row then holds the direction signal explicitly. Swapping a and b swaps the blocks and flips the sign of the differences: easy to test.
2. **One symmetric block plus a separate direction function.** `pair_features(a, b)` gives symmetric features only (max, mean of both directions). `direction_features(a, b)` gives the lopsided ones. Cleaner split between loop 9 and loop 10, but two lists to keep in step.

**B. How are per-column values summarized?**
1. **Plain summaries:** mean, minimum and maximum over the aligned columns, every column counted once.
2. **Weighted by how informative a column is:** each column weighted by `log(1 + n_distinct)`, so a 2-value column counts much less than a 10,000-value one. This is the spec's "weight rare values over common ones" at the column level, and it is pair-local (it doesn't need corpus-wide counts).

**C. What does a feature that can't be computed hold?**
1. **NaN (missing).** XGBoost treats it natively, and "unknown" stays different from "zero".
2. **A sentinel such as −1, plus a 0/1 "available" flag.** Works with any model, but doubles some features and the sentinel can be mistaken for a value.

## Common pitfalls
- **Column order leaks in.** Summaries must not depend on the order of columns in either table. Shuffle the columns: every feature must stay the same.
- **Division by zero.** A table with no aligned columns, no rows in the row sketch or no numeric columns must give NaN, not an error or `inf`.
- **The list drifts.** The model is trained on one feature order. If a name is added or reordered later, an old model silently reads the wrong numbers. Keep one constant list of names and test it.
- **Leaking the label.** Nothing from the recipe (kind, labels, steps) may enter a feature. Only sketches and alignments.
- **Names sneaking into other groups.** Only the names group may read column names.
- **Wide tables.** Alignments of 1,000-column tables are big; keep each feature a single pass over the alignment, not a pass per column.
