# Model card: relation model (Phase 4)

Cross-validation numbers come from `results/phase4_validation.json` (git SHA `c6ce2a5`, seed 20260101, clean tree). Test numbers come from `results/phase5_test.json` (written at `f8fdf5e`, clean tree), the single frozen test run (D-049). Where no committed file has a number, the card says "not yet measured".

## What it does
Given two tables A and B, the model estimates:
- whether they are related;
- which edge type applies (PARENT_OF, SIBLING, UNRELATED);
- if one is the parent of the other, which of 8 change labels apply (EXACT_COPY, ROW_SUBSET, COLUMN_SUBSET, NUMERIC_TRANSFORM, RECODE, NOISE, MERGE, TARGET_CHANGE).

It reads sketches only, never raw rows.

## Who wrote what
- `datasetdna/models/relation.py`, `calibrate.py` and `train.py`, and `features/pair_features.py`: written by the owner, by hand (`docs/OWNERSHIP.md`).
- Contracts, tests, the feature harness, the baselines, the validation report, the evidence text and this card: written by the assistant.

## Design
- **Edge model.** One 3-class XGBoost model over the 51 pair features (D-040, D-041).
- **Related score.** The related chance is `1 − P(UNRELATED)`.
- **Label models.** Eight yes/no models are trained only on PARENT_OF pairs.
- **Order-free.** Every row is used in both orders in training, and predictions average both orders, so the order of A and B does not matter.
- **Calibration.** Platt scaling, cross-fitted on out-of-fold chances (D-043, D-044).

## Training data
- **Pairs.** Benchmark v2, train and validation splits only: 2,085 pairs (1,390 PARENT_OF, 278 SIBLING, 417 UNRELATED) from 139 base datasets.
- **Never read.** The test split.
- **Tables.** Synthetic derivations of public OpenML tables, so they have no real upload dates and no real hub noise.

## Evaluation
**Method.** 5-fold GroupKFold, grouped by the base dataset of table A (D-045).

**Related vs unrelated (calibrated, pooled over folds):**

| Metric | Model | D-038 aim |
|---|---|---|
| F1 | 0.9922 | ≥ 0.85 |
| AUC | 0.997 | ≥ 0.90 |
| ECE (10 bins) | 0.0061 | ≤ 0.05 |
| Brier | 0.0115 | none set |
| False friends predicted related | 0.1223 (of 139) | ≤ 0.20 |

**Spread over folds.** F1 0.9922 ± 0.0026; AUC 0.9971 ± 0.0024.

**Baselines on the same folds (F1 / AUC):**

| Baseline | F1 | AUC |
|---|---|---|
| Always related | 0.8889 | 0.5 |
| Column-name match | 0.9563 | 0.7782 |
| Shape match | 0.9343 | 0.7017 |
| Value overlap | 0.9564 | 0.8812 |

80% of pairs are related, so F1 flatters every method. AUC is the fairer comparison.

**Edge type.** Accuracy 0.8767. Siblings are mostly called PARENT_OF: 178 of 278 (see `docs/NEGATIVE_RESULTS.md`).

**Labels (on PARENT_OF pairs, calibrated, pooled):**

| Label | Positives | Precision | Recall | F1 | AUC |
|---|---|---|---|---|---|
| ROW_SUBSET | 527 | 0.9375 | 0.9108 | 0.924 | 0.9891 |
| COLUMN_SUBSET | 334 | 0.8501 | 0.8832 | 0.8664 | 0.981 |
| NUMERIC_TRANSFORM | 510 | 0.8252 | 0.7588 | 0.7906 | 0.8954 |
| NOISE | 161 | 0.8162 | 0.6894 | 0.7475 | 0.9585 |
| EXACT_COPY | 82 | 0.75 | 0.7317 | 0.7407 | 0.9876 |
| MERGE | 139 | 0.7153 | 0.741 | 0.7279 | 0.9717 |
| RECODE | 180 | 0.7815 | 0.6556 | 0.713 | 0.9266 |
| TARGET_CHANGE | 82 | 0.25 | 0.0122 | 0.0233 | 0.7585 |

**Feature-group ablations.** Each group was set to missing and the whole cross-validation rerun. Related AUC stays between 0.9898 (without shape) and 0.9974 (without alignment).

## Test split (the single frozen run)
360 pairs from 24 bases never seen in training, scored once with the frozen bundle (D-048). Each value has a 95% interval from a bootstrap that redraws whole bases (D-050).

| Metric | Model | D-038 aim |
|---|---|---|
| F1 | 0.9948 [0.9896, 0.9983] | ≥ 0.85 |
| AUC | 0.9974 [0.9905, 1.0] | ≥ 0.90 |
| ECE (10 bins) | 0.0098 [0.0042, 0.0198] | ≤ 0.05 |
| Brier | 0.0071 [0.001, 0.0154] | none set |
| False friends predicted related | 0.0833 [0.0, 0.2083] (of 24) | ≤ 0.20 |

**Baselines on test (F1 / AUC):** SimClone (reimplemented, D-051) 0.9612 / 0.9585, and it calls 0.75 of false friends related; value overlap 0.9628 / 0.928; column names 0.9568 / 0.7843; shape 0.9379 / 0.6932; always related F1 0.8889. Cut-offs and SimClone's forest were fitted on train+val only.

**Edge type on test.** Accuracy 0.8944 [0.8639, 0.9222]. 28 of 48 siblings were called PARENT_OF.

**Labels on test (F1).** ROW_SUBSET 0.9455, NUMERIC_TRANSFORM 0.8691, COLUMN_SUBSET 0.8571, NOISE 0.8438, MERGE 0.8235, RECODE 0.5862, EXACT_COPY 0.5833 (11 positives), TARGET_CHANGE 0.0. Macro F1 0.6886 [0.6366, 0.734].

Figures: `results/figures/reliability.png`, `edge_confusion.png`, `label_f1.png`, `baselines_auc.png`. Mistakes: `docs/FAILURE_GALLERY.md`.

## Real families (Phase 6)
The frozen bundle, unchanged, on 25 documented families of real OpenML and UCI tables (116 tables, 299 within-family pairs; D-056). Candidates come from the LSH index over 246 tables, top 10 per table. "Found" means a documented pair is in the top 10 and called related. Intervals redraw whole families. Source: `results/phase6_real_families.json`.

| Group | Families | Pairs | Found | In top 10 |
|---|---|---|---|---|
| No member in the benchmark (headline) | 7 | 87 | 0.5632 [0.3972, 0.7466] | 0.7011 |
| A member in train or val | 15 | 200 | 0.5 [0.08, 0.7741] | 0.595 |
| A member in test | 3 | 12 | 0.6667 [0.6186, 1.0] | 1.0 |

**Hand check (owner, D-059).** Of the top 30 open edges by confidence, the owner judged 10 related: precision@30 0.3333 [0.1923, 0.5122] (Wilson). The model called 24 of the 30 related, 14 of them wrongly. Source: `results/phase6_hand_check.json`.

**Cross-hub.** A model trained only on UCI-built pairs finds 0.5747 of the headline pairs and calls 11 of the 20 rejected edges related (`results/phase6_cross_hub.json`).

## Known limits
- **Golden false friend.** The golden false friend C is predicted related (`docs/NEGATIVE_RESULTS.md`). Same names, same value domain and few columns leave the features little to separate it.
- **TARGET_CHANGE.** It is almost never found.
- **Grouping.** Unrelated pairs borrow table B from another base, so that base can appear in training folds (D-045). This makes unrelated pairs slightly easier.
- **Siblings.** On both cross-validation and test, most sibling pairs are called parent-child.
- **Real hub tables.** On real families it finds about half the documented pairs (see above). Search misses tables made only of low-cardinality columns, which the index skips for privacy. The model leans on column names: renamed re-uploads are often missed. Tables that share a metric schema without sharing data (NASA defect sets, ChaLearn tasks) are called related. All in `docs/NEGATIVE_RESULTS.md`.

## Evidence
`datasetdna/models/evidence.py` explains each prediction with TreeSHAP values (D-046):
- the top reasons for and against "related", in plain words;
- each reason quotes one aggregate feature value.

A test scans the evidence built from the golden tables for cell values.

## Use
- **Loading.** `train.load` reads only this project's own bundle files. Never load an uploaded pickle (the Phase 9 rule).
- **Where the bundle lives.** `data/cache/models/phase4_bundle.pkl` (gitignored). Its SHA-256 is recorded in the result file.
