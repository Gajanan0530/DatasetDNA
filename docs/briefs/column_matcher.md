# Brief: column matcher (`datasetdna/align/column_matcher.py`)

Phase 3, module loop 7. Owner writes the file. Contract: `docs/contracts/column_matcher.md` (after the design choices below).

## What it does, in plain words
The index (loop 5) found a suspect parent table. Now we line up the two tables column by column:
- each child column gets **at most one** parent column, and each parent column at most one child column;
- a child column with no partner is **new** (for example an added ID or a derived feature);
- a parent column with no partner is **dropped**;
- each matched pair carries the transform found by loop 6 (exact, rounded, scaled, binned, recoded) and its score.

The matcher reads sketches only. **Column names never change a score or a match.** The one exception: two columns whose sketches are identical in every other way can't be told apart, so their names fix the order, purely to keep the answer repeatable. Renaming a column is a common mutation, and names would also let a false friend through ("id", "value").

## The two steps
1. **Score every pair.** Build a table (a matrix) with one row per child column and one column per parent column. Each cell holds a pair score in [0, 1].
2. **Assign.** Pick the set of one-to-one pairs with the highest total score. This is the *assignment problem*, and the spec names the Hungarian algorithm for it. Afterwards, pairs scoring below a cutoff are undone: those columns become new or dropped.

Why not greedy (take the best cell, then the next best, and so on)? Greedy can lock in a good pair that blocks two better ones. Example: child A fits parent X at 0.9 and parent Y at 0.85; child B fits X at 0.8 and Y at 0.1. Greedy takes A–X (0.9), then B–Y (0.1), total 1.0. The best assignment is A–Y and B–X, total 1.65.

## Everyday analogy
Seating guests at a wedding from a list of who gets on with whom. Each seat takes one guest. You want the happiest room overall, not the happiest first guest. Anyone who gets on with no one at the table sits alone (new or dropped).

## Terms, one line each
- **Cost matrix:** the pair scores turned into costs (for example `1 − score`), because the standard solver minimizes.
- **Hungarian algorithm:** a classic method that finds the best one-to-one assignment exactly, in roughly cubic time in the number of columns.
- **Rectangular:** child and parent tables often have different column counts. The solver handles that: the extra columns stay unassigned.
- **Cutoff:** the lowest pair score we still accept as a match.

## Design choices (owner decides before the contract)
**A. What is the pair score?**
1. **The loop 6 result score** (`detect_transform(child, parent).score`), with every kind counted the same. Simple. But shape-only kinds (scaled) can score near 1.0 for unrelated columns of the same shape.
2. **The loop 6 score, weighted by how strong the evidence is.** Value evidence (exact, rounded, binned) counts fully. Shape-only and count-only evidence (scaled, recoded) is multiplied by a weight below 1 (for example 0.8). When a real value match exists, a shape lookalike then can't take its place.
3. **A new mix** of containment, kind agreement and distribution distance, separate from loop 6. More to tune, and it repeats loop 6's work.

**B. How is the assignment solved?**
1. **`scipy.optimize.linear_sum_assignment`.** A tested library solver. It adds `scipy` as a new dependency (free, open source, about 40 MB installed).
2. **You write the Hungarian algorithm by hand.** Good practice, but it is long and easy to get subtly wrong. The tests would compare it with a brute-force search on small tables.

## Common pitfalls
- **Names leak in through ordering.** If ties are broken by column position, then shuffling the columns changes the answer. The result must not depend on column order. Put the columns in an order based on sketch content first; use the name only as the very last key.
- **Unrelated numeric columns look alike.** Many numeric columns share a bell shape. The cutoff and the evidence weights are what keep them apart.
- **One-hot encoding** turns one parent column into several child columns. A one-to-one matcher can't express that in v1: those child columns come out as new. The detection experiment measures how often this happens.
- **Empty sides.** A table with no columns, or no kept columns, must give "everything new" or "everything dropped", not an error.
- **Cost of the matrix.** Wide tables have hundreds of columns, so a pair matrix can have 100,000 cells, each one a `detect_transform` call. Skip pairs that can't match (for example a numeric child against a text parent with no shared values) as cheaply as possible.
