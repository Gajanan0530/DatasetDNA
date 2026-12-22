# Brief: direction model (`datasetdna/models/direction.py`)

Phase 4, module loop 10. Owner writes the file. Contract: `docs/contracts/direction.md` (after the design choices below).

## What it does, in plain words
Loop 9 says *whether* two tables are parent and child. This module says *which one* is the parent, or "undetermined" when the evidence is too weak (the spec requires the model to be allowed to abstain).

Input: loop 8 feature rows for pairs. Output: for each row, the chance that table `a` is the parent. A separate small function turns that chance into a decision: `A_IS_PARENT`, `B_IS_PARENT` or `UNDETERMINED`.

Training data: every PARENT_OF pair in train+val (parent_child, grandparent and merge: 1,390 pairs). In the benchmark the parent is always `a`, so each pair is used twice: as given (answer "a is parent") and swapped (answer "b is parent"). The two classes are then exactly balanced.

Not here: whether the pair is related at all (loop 9), calibrating the chance (loop 11), choosing the abstain threshold and running cross-validation (loop 12). No date features (D-039).

## The key property: swapping must flip the answer
If the tables are passed the other way round, the chance that `a` is the parent must become one minus the old chance. Written out: `p(swap(f)) = 1 − p(f)`. A plain classifier doesn't promise this; it could say "a is parent" with 0.7 for one order and also 0.7 for the other order, which contradicts itself.

A nice consequence: when the two tables look identical (an exact copy), the features don't change under the swap, so a model with this property gives exactly 0.5 and abstains on its own. That is the right answer: content alone can't tell which copy came first.

## Everyday analogy
Two photocopies of a page. The one with more smudges, cut-off edges and missing lines is the later copy. If you can't see any difference, you honestly say "can't tell", not a guess dressed as an answer.

## Terms, one line each
- **Antisymmetric:** swapping the inputs turns `p` into `1 − p`.
- **Abstain / undetermined:** refusing to pick a direction when the chance is close to 0.5.
- **Threshold:** how sure the model must be to pick a side; for example 0.7 means pick `a` only if `p ≥ 0.7`, pick `b` only if `p ≤ 0.3`.
- **Abstain rate:** the share of pairs left undetermined. The D-038 aim: direction accuracy ≥ 0.80 with an abstain rate ≤ 0.20.

## Design choices (owner decides before the contract)
**A. How is the "swap flips the answer" property made sure?**
1. **Train both ways, then average both ways.** One XGBoost model `q`, trained on each pair as given and swapped. Predict `p = (q(f) + 1 − q(swap(f))) / 2`. The property then holds by construction (testable), and identical tables give exactly 0.5.
2. **Train both ways, predict once.** Use `q(f)` directly. Training both ways pushes the model toward the property, but nothing guarantees it, so the two orders can disagree a little (or a lot on unusual pairs).

**B. Which pairs train the model?**
1. **All PARENT_OF pairs** (parent_child, grandparent, merge). More data; in all three, `a` really is the ancestor.
2. **Direct parent_child pairs only.** Cleaner signal, but about a fifth fewer pairs, and grandparent and merge pairs at prediction time are then cases the model never saw.

**C. Where does the abstain threshold live?**
1. **A small function `decide(p, threshold)`, with the threshold passed in.** Loop 12 picks the threshold on the cross-validation folds, using *calibrated* chances from loop 11, to keep abstain ≤ 0.20. The model itself only outputs chances.
2. **A fixed threshold constant inside the module** (for example 0.7). Simpler, but it is set by hand, before calibration, and isn't tuned to the abstain aim.

Fixed for everyone: XGBoost settings are loop 9's `XGB_PARAMS`, and the swap is loop 9's `swap_features`, both imported, so there is one source of truth.

## Common pitfalls
- **Copying the swap logic** instead of importing `swap_features`: two copies drift apart.
- **The 0.5 tie:** with threshold 0.5, a chance of exactly 0.5 must be undetermined, not "a is parent".
- **Deciding on raw chances:** the threshold should be applied to calibrated chances, so `decide` takes any chance array and doesn't call the model itself.
- **Leakage through orientation:** the benchmark's "a is parent" must never be visible as a feature. Training on swapped copies is what removes it.
- **Randomness:** seed everything, one thread.
