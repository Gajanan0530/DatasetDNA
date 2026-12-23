# Brief: calibration (`datasetdna/models/calibrate.py`)

Phase 4, module loop 11. Owner writes the file. Contract: `docs/contracts/calibrate.md` (after the design choices below).

## What it does, in plain words
Loops 9 and 10 give chances, but a model's "0.8" doesn't automatically mean "right 8 times out of 10". Boosted trees are often over- or under-confident. Calibration learns a small correction curve: it takes the model's raw chance and returns a chance that matches how often the model was actually right.

This module has three parts:
- a **calibrator** for one yes/no output: `fit(raw chances, true answers)`, then `transform(raw chances)`;
- **ECE** (expected calibration error) and **Brier score**, the two numbers that say how well calibrated a set of chances is (owner's choice, D-039);
- **reliability data**: per-bin counts and averages, for the reliability plot in the validation report.

It is used on each yes/no output: "related", each of the 8 labels, and direction. Loop 12 fits each calibrator on **out-of-fold** chances, never on chances the model gave for its own training rows (those are too confident).

## Everyday analogy
A weather forecaster who says "80% rain" but it rains only 6 days in 10 on such days. You don't retrain the forecaster; you keep a small lookup that turns their "80%" into "60%". The lookup is the calibrator. ECE is the average gap between what they say and what happens.

## Terms, one line each
- **Platt scaling:** fit `sigmoid(a · logit(p) + b)` to the true answers. Two numbers; a smooth S-shaped correction.
- **Isotonic regression:** fit any rising staircase. Very flexible; needs plenty of data on both sides or it memorizes noise.
- **logit:** `log(p / (1 − p))`; turns a chance into a number on the whole line. Chances of exactly 0 or 1 need clipping first.
- **ECE:** split chances into bins; in each bin, compare the average chance with the share of "yes"; average those gaps, weighted by bin size. 0 is perfect. D-038 aim: ≤ 0.05.
- **Brier score:** the average of `(p − y)²`. Lower is better; it rewards both calibration and sharpness.
- **Out-of-fold:** a chance for a pair produced by a model that never saw that pair's base dataset in training.

## The direction catch
Loop 10 guarantees `p(swap) = 1 − p` and exactly 0.5 for identical tables. A careless calibrator breaks this: Platt's `b` shifts 0.5 away from 0.5, and then an exact copy would be called "a is parent". So the direction calibrator must keep 0.5 at 0.5 and stay mirror-symmetric. Choice C is about this.

## Design choices (owner decides before the contract)
**A. Which method?**
1. **Platt everywhere.** Two numbers per output, smooth, stable even for rare labels (EXACT_COPY and TARGET_CHANGE have 82 positives each). Can't fix every curve shape.
2. **Isotonic everywhere.** Fits any rising shape, but with few positives it becomes a jagged staircase and many different raw chances get the same output (ties hurt ranking).
3. **Isotonic when both sides are big, Platt otherwise** (for example, isotonic only if there are at least 200 yes and 200 no answers). Best of both, at the cost of one more rule to test.

**B. How are ECE bins made?**
1. **10 equal-width bins** ([0, 0.1), [0.1, 0.2), … [0.9, 1.0]). The most common definition, easy to compare with papers.
2. **15 equal-width bins.** Finer, but bins get thin with our data sizes.
3. **10 equal-count bins.** Every bin has the same number of pairs; less noisy, but bin edges move between runs, so numbers are harder to compare.

**C. How is direction calibrated?**
1. **A symmetric option on the calibrator.** For Platt, drop `b` and fit `sigmoid(a · logit(p))`. Because `logit(1 − p) = −logit(p)`, the output still flips under the swap, and 0.5 stays exactly 0.5. The fit also adds the mirrored copies `(1 − p, 1 − y)`. For this form they don't move the answer in principle, but they make sure both classes are present (direction data can be all "a is parent"), which the fitting library requires.
2. **Ordinary calibration.** Simpler, but exact copies may no longer score 0.5, and the two orders can disagree a little.

## Common pitfalls
- **Calibrating on training-row chances:** they are overconfident; always use out-of-fold chances (loop 12's job, but the reason belongs here).
- **logit of 0 or 1:** clip chances to `[eps, 1 − eps]` first.
- **Empty ECE bins:** skip them; they carry zero weight.
- **The last bin:** a chance of exactly 1.0 belongs in the top bin, not in an eleventh one.
- **Reporting ECE on the data the calibrator was fit on:** it will look better than it is. Loop 12 reports it on held-out folds.
