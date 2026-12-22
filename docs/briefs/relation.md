# Brief: relation model (`datasetdna/models/relation.py`)

Phase 4, module loop 9. Owner writes the file. Contract: `docs/contracts/relation.md` (after the design choices below).

## What it does, in plain words
Loop 8 turns a pair of tables into 51 numbers. This module learns, from the benchmark, what those numbers say about the pair:
- **edge type**: is the pair `PARENT_OF` (one table came from the other), `SIBLING` (they share a parent) or `UNRELATED`?
- **related**: the chance the pair is not unrelated;
- **labels**: for a parent–child pair, which changes were made: EXACT_COPY, ROW_SUBSET, COLUMN_SUBSET, MERGE, RECODE, NUMERIC_TRANSFORM, TARGET_CHANGE, NOISE. Several can apply at once (multi-label).

It does **not** decide the direction (loop 10), calibrate the probabilities (loop 11) or run cross-validation (loop 12). It is the model itself: `fit` on feature rows, `predict` probabilities.

What the benchmark gives us (train+val, 2,085 pairs): 1,390 PARENT_OF (parent_child, grandparent, merge), 278 SIBLING, 417 UNRELATED (278 unrelated, 139 false friends). Label counts range from 527 (ROW_SUBSET) down to 82 (EXACT_COPY, TARGET_CHANGE).

## The trap: the benchmark always lists the parent first
In every recipe, table `a` is the parent and `b` the child. Real queries don't come that way: when the system meets two tables, it doesn't know which one is older. A model trained only on (parent, child) rows can learn "the first table is the parent" as a shortcut, and its "related" score could change when the same two tables arrive the other way round. Choice B below is about removing that shortcut.

A helpful fact from loop 8: swapping the tables just swaps the `ab_*` and `ba_*` blocks and flips the sign of each `diff_*`. So the swapped row can be made from the original row, with no new sketching. The contract will ask for a small `swap_features` function that does exactly that.

## Everyday analogy
A family-court clerk with a stack of case files. First question: are these two people family at all, and how (parent, sibling, stranger)? Only for parent cases: what kind of resemblance is it (same face, same surname, same blood group)? Which of the two is the parent is a separate question, for a different clerk (loop 10).

## Terms, one line each
- **XGBoost:** gradient-boosted decision trees: many small trees, each one fixing the mistakes of the ones before (owner's choice, D-039).
- **Multi-class:** exactly one answer out of several (edge type).
- **Multi-label:** any number of yes/no answers at once (the 8 labels).
- **One-vs-rest:** one yes/no model per label.
- **Orientation:** which table is passed as `a` and which as `b`.
- **Class weight:** counting rare examples more during training. It helps rare classes be found, but it skews the probabilities, which loop 11 then has to undo.

## Design choices (owner decides before the contract)
**A. How are the models laid out?**
1. **One edge-type model, plus label models trained on PARENT_OF pairs only.** A 3-class XGBoost model gives P(PARENT_OF), P(SIBLING), P(UNRELATED); "related" is `1 − P(UNRELATED)`. Eight yes/no label models learn only from parent–child pairs, so they answer "if this is a parent–child pair, which changes?". Related and edge type can never disagree.
2. **Separate yes/no models for everything.** One related-vs-unrelated model, one edge-type model and eight label models, all trained on every pair (labels are 0 for non-parent pairs). Simpler to explain one by one, but "related" and "edge type" can contradict each other, and label models spend effort on pairs that have no labels.

**B. How is the "parent first" shortcut removed?**
1. **Both orientations, averaged.** `fit` trains on every pair twice: as given and swapped (same targets: edge type and labels don't depend on order). `predict` scores both orientations and averages them. The output is then exactly the same whichever table comes first (testable).
2. **A fixed order rule.** Before training and predicting, put the bigger table (more rows, then more columns) first. One row per pair, no averaging. But parents are usually bigger, so the rule partly decides the order for the model, and ties need a tie-breaker.

**C. What about rare labels?**
1. **No class weights; let loop 11 calibrate.** Probabilities stay honest, and calibration only has to fine-tune them.
2. **Balanced class weights.** Rare labels (EXACT_COPY, TARGET_CHANGE) get more say in training, at the cost of skewed probabilities that calibration must correct.

Fixed for everyone (not a choice): XGBoost settings come from one constant in the module (for example 300 trees, depth 4, learning rate 0.05, seeded, single-threaded so results repeat). Tuning, if any, is loop 12's job.

## Common pitfalls
- **The order shortcut** (above). Test: swap every row, and predictions must not change.
- **Feature order drift.** The model must store `FEATURE_NAMES` and refuse rows with a different width (the loop 8 explain check).
- **Labels for non-parent pairs.** Siblings and strangers have no labels. Don't train label models to say "no" to them if the label models are meant for parent–child pairs only (choice A1).
- **A label never seen in a training fold.** With grouped folds, a fold may lack one label entirely (82 EXACT_COPY pairs over 139 bases). The model must not crash; it should predict a constant for that label.
- **Randomness.** Seed everything and use one thread, so the same data gives the same model on every machine.
- **NaN.** Leave missing features as NaN; XGBoost handles them. Don't fill with 0.
