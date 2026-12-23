# Model card: direction model (Phase 4)

Cross-validation numbers come from `results/phase4_validation.json` (git SHA `c6ce2a5`, seed 20260101, clean tree). Test numbers come from `results/phase5_test.json` (written at `f8fdf5e`, clean tree), the single frozen test run (D-049). Where no committed file has a number, the card says "not yet measured".

## What it does
For a parent-child pair, the model estimates which table is the parent, or abstains. It reads sketches only.

## Who wrote what
- `datasetdna/models/direction.py`, `calibrate.py` and `train.py`: written by the owner, by hand.
- Tests, the validation report, the evidence text and this card: written by the assistant.

## Design
- **Model.** One binary XGBoost model (D-042), trained on each PARENT_OF pair as given and swapped, with opposite targets.
- **Score.** The prediction is `p = 0.5 + (q(f) − q(swap f)) / 2`. So swapping A and B turns `p` into `1 − p`, and identical content scores exactly 0.5.
- **Calibration.** Symmetric Platt calibration (no intercept) keeps that property (D-043).
- **Threshold.** The abstain threshold is the highest value in 0.50…1.00 whose abstain rate is at most 0.20 on cross-fitted calibrated chances (D-044). It came out at **0.63**.

## Training data
The same 1,390 PARENT_OF pairs of benchmark v2 train+val as the relation model (parent_child, grandparent and merge pairs).

## Evaluation
**Method.** 5-fold GroupKFold by base dataset.

| Metric | Value | D-038 aim |
|---|---|---|
| Accuracy on decided pairs | 0.886 | ≥ 0.80 |
| Abstain rate | 0.1986 | ≤ 0.20 |
| Over folds | accuracy 0.8863 ± 0.0259, abstain 0.1986 ± 0.0195 | none set |
| Shuffle-only exact copies (55) | abstain 1.0 | undecidable by design |
| Excluding those copies (1,335) | accuracy 0.886, abstain 0.1655 | none set |
| Confidence calibration (1,282 pairs with p ≠ 0.5) | ECE 0.023, Brier 0.1072 | none set |

**Caveat.** The threshold is chosen on the same out-of-fold chances used to report accuracy, so the accuracy is slightly optimistic (D-044).

**Baseline: "the bigger table is the parent".** Accuracy 0.7818 with abstain 0.3108.

**Ablations.** Without the shape features, accuracy drops to 0.7973. Without any other single group it stays between 0.8814 and 0.8860. Much of the signal is size.

## Test split (the single frozen run)
240 parent pairs from 24 unseen bases, threshold 0.63 frozen. 95% intervals redraw whole bases (D-050).

| Metric | Value | D-038 aim |
|---|---|---|
| Accuracy on decided pairs (194) | 0.9278 [0.8872, 0.9637] | ≥ 0.80 |
| Abstain rate | 0.1917 [0.1417, 0.2375] | ≤ 0.20 |
| Shuffle-only exact copies (7) | abstain 1.0 | undecidable by design |
| Excluding those copies | accuracy 0.9278, abstain 0.1674 | none set |
| Confidence calibration | ECE 0.0487 | none set |

The abstain rate meets the aim, but its interval reaches past 0.20. The baseline "bigger table is the parent" gets 0.7716 with abstain 0.325. Figure: `results/figures/reliability.png` (right panel).

## Real families (Phase 6)
On the 20 parent-to-child steps that a source documents (D-056), the frozen model decided 10 and got 9 right; it abstained on the other 10 (`results/phase6_real_families.json`, `derivations`). The UCI-trained model decided 8 and got 0.625 right (`results/phase6_cross_hub.json`). Too few steps for an interval to mean much.

## Known limits
- **Exact copies.** Content-identical copies (shuffles) can never get a direction from content. Upload dates could help on real hubs, but dates are left out of training because benchmark tables have none (D-039).
- **Children as large as the parent.** These depend on weaker signals.
- **Real hubs.** Measured only on 20 documented steps (above); a larger real test is not yet measured.

## Evidence
`evidence.direction_shap` gives the reasons behind the chosen direction: the direction model's TreeSHAP values on the pair minus those on the swapped pair (D-046). When the model abstains, the text says so and gives the confidence and the threshold.
