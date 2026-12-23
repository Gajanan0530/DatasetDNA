# Brief: training and freezing (`datasetdna/models/train.py`)

Phase 4, module loop 12, the last owner module of the phase. Owner writes the file. Contract: `docs/contracts/train.md` (after the design choices below).

## What it does, in plain words
It ties loops 9–11 together:
1. **Cross-validation by base dataset.** Split the train+val pairs into 5 folds so that no base dataset is in two folds (GroupKFold, seeded). For each fold, train the relation and direction models on the other 4 folds and predict the held-out fold. That gives every pair an **out-of-fold** chance: a chance from a model that never saw its base dataset.
2. **Calibration** of those chances (loop 11): "related", each label, and direction (symmetric).
3. **The direction threshold** (loop 10's `decide`), chosen on calibrated out-of-fold direction chances.
4. **The final models:** train the relation and direction models once more on all train+val pairs, attach the calibrators and the threshold, and **save** everything with the feature list, the seed and the code version.
5. **Load and predict:** load a saved bundle, check that its feature list matches today's `FEATURE_NAMES`, and score new pairs.

The test split is never touched here. Metrics (F1, AUC, ECE …) are computed from the out-of-fold outputs by the validation report, which is assistant work (`eval/phase4_validation.py`).

## Everyday analogy
A school exam board. Each teacher sets questions for the other classes, never their own (cross-validation by group). The board checks how well marks match true ability on those cross-marked papers (calibration), sets a pass mark (threshold), and then prints one final answer key for the real exam, sealed with the date and edition (saving with feature list, seed and code version).

## Terms, one line each
- **GroupKFold:** k-fold splitting where every row of a group (here, a base dataset) lands in the same fold.
- **Out-of-fold (OOF) chance:** a pair's chance from the fold model that didn't train on its base.
- **Cross-fitted calibration:** for fold `k`, fit the calibrator on the OOF chances of the *other* folds and apply it to fold `k`. The calibrated OOF chances are then honest too.
- **Bundle:** the saved final models plus calibrators, threshold and metadata.

## Design choices (owner decides before the contract)
**A. How are calibrated out-of-fold chances produced?**
1. **Cross-fitted.** For each fold, calibrators fitted on the other folds' OOF chances. Honest numbers for the report (loop 11's Q1(b)). The final calibrators are then fitted on all OOF chances.
2. **One fit on all OOF chances, reported on the same chances.** Simpler, but the reported ECE flatters the model: it is measured on the data the calibrator was fitted on.

**B. How is the direction threshold picked?** Candidates are 0.50, 0.51, … 1.00, on calibrated OOF direction chances of PARENT_OF pairs.
1. **The highest threshold whose abstain rate is ≤ 0.20.** Spends the whole abstain budget to get the most accurate decisions.
2. **The lowest threshold whose accuracy on decided pairs is ≥ 0.80.** Abstains as little as possible once accuracy is good enough; needs a rule for when no threshold reaches 0.80.

**C. How is the bundle saved?**
1. **One pickle file plus a JSON sidecar** (feature names, seed, code version, threshold, library versions). `load` reads the JSON first and refuses a mismatched feature list before unpickling. Simple; pickle must only ever load files we made ourselves.
2. **No pickle:** XGBoost's own JSON format for each model, plus JSON for the calibrator numbers and metadata. Safer to share and readable, but much more code (and a format to keep in step with loops 9–11).

## Common pitfalls
- **Leakage across folds:** a base in two folds lets the model memorize it. Test: no group appears in two folds.
- **Calibrating on in-fold chances:** see loop 11, Q1.
- **A label with no positives in a fold:** the label model is a constant there (loop 9), and its calibrator can't be fitted; use the raw chance for that fold. Undefined recall is the report's problem (loop 9 note).
- **Feature list drift:** the loop 8 explain check. `load` must refuse a bundle whose feature names differ from today's.
- **Exact copies (shuffle-only)** are undecidable by design; they will show up as abstains (loop 10 note). The threshold rule must not be "tuned" to hide them.
- **Randomness:** one seed drives the folds and every model.
