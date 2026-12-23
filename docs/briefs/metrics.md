# Brief: evaluation metrics (`eval/metrics.py`)

Phase 5, module loop 13. Owner writes the file. Contract: `docs/contracts/metrics.md` (after the design choices below).

## What it does, in plain words
Phase 5 runs the frozen model on the test split **once**. Every number from that run comes out of this module. It has three parts:
- **scores for yes/no answers:** precision, recall and F1, for "related" and for each change label;
- **scores for direction:** accuracy on the pairs the model decided, and the share it abstained on;
- **how sure we are of a number:**
  - the mean and spread over cross-validation folds;
  - a **bootstrap confidence interval** for the single test run.

ECE and Brier already live in `models/calibrate.py` (D-039), and AUC comes from scikit-learn. This module does not repeat them, but the bootstrap must work with any of them.

## Everyday analogy
You taste one spoonful of soup and say "salty enough". How sure are you? Taste many spoonfuls, drawn at random from the pot, and see how much your verdict moves. The bootstrap does that with the test set. It redraws the test set many times, with replacement, recomputes the score each time, and reports the range that holds the middle 95% of the scores.

The catch: our "spoonfuls" are not independent. The 360 test pairs come from only 24 base datasets, and pairs from one base are near-copies of each other's mistakes. So we draw whole **bases**, not single pairs. Drawing pairs would pretend we had 360 independent tests and give an interval that is too narrow.

## Terms, one line each
- **Precision:** of the pairs called "yes", the share that really are.
- **Recall:** of the real "yes" pairs, the share called "yes".
- **F1:** `2·P·R / (P + R)`, a single number that is low if either is low.
- **Undefined:** recall with no real "yes" pairs, or precision with no "yes" calls, is 0/0. It is not 0 (the loop 9 note).
- **Bootstrap:** recompute a score on many random redraws of the data, to see how much it wobbles.
- **Cluster (group) bootstrap:** redraw whole groups (here: base datasets), keeping each group's pairs together.
- **Percentile interval:** the 2.5th and 97.5th percentiles of the redrawn scores give a 95% interval.

## Design choices (owner decides before the contract)
**A. What does the bootstrap redraw?**
1. **Whole bases (cluster bootstrap), percentile interval.** Honest about the 24 bases. Simple. Intervals will be wide, which is the truth.
2. **Single pairs, percentile interval.** The textbook version. With pairs clustered by base, the interval is too narrow.
3. **Whole bases, stratified by edge type.** Redraws bases separately for each edge type, so every redraw keeps unrelated pairs. More code, and a base's pairs of different types get split apart.

**B. What does a score return when it is undefined (0/0)?**
1. **`None`.** Python's "no value". It can't sneak into an average by accident; callers must handle it. JSON writes it as `null`.
2. **`NaN`.** Works inside NumPy arrays, but `np.mean` silently gives NaN, and it is easy to miss.
3. **Raise an error.** Safest, but every caller then needs a `try` for a case that is normal (a fold with no TARGET_CHANGE pair).

**C. How is a redraw with an undefined score handled in the bootstrap?**
1. **Skip it, and report how many redraws were valid.** The interval uses only valid redraws, and the reader sees if many were lost.
2. **Count it as 0.** Simple, but drags the interval down for no real reason.
3. **Redraw again until it is defined.** Hides the problem and can loop for a long time on rare labels.

## Common pitfalls
- **Re-seeding inside the loop:** gives the same redraw every time. Make one generator from the seed and use it throughout.
- **Bases are drawn with replacement:** a base can come up twice. Its pairs then count twice. That is intended.
- **Mixing the score functions' inputs:** `y_true` and `y_pred` are yes/no arrays of the same length. Check lengths and raise a `ValueError` otherwise.
- **The direction score:** accuracy counts only decided pairs. A pair the model abstained on is neither right nor wrong. Abstaining on everything leaves accuracy undefined, not 0.
- **Percentiles of a handful of values:** with few valid redraws, the interval means little. That's why choice C reports the count.
