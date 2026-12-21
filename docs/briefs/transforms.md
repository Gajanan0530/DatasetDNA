# Brief: transform detectors (`datasetdna/align/transforms.py`)

Phase 3, module loop 6. Owner writes the file. Contract: `docs/contracts/transforms.md` (after the design choice below).

## What it does, in plain words
The index (loop 5) found a suspect parent. The matcher (loop 7) will pair each child column with a parent column. This module answers the next question: **what happened to the values on the way?**

You get two column sketches, one child and one parent. You answer with one outcome:
- **exact:** the child kept the parent's values as they were;
- **rounded:** the child's numbers are the parent's, rounded to a step (for example to the nearest 1,000);
- **scaled:** child = a × parent + b, such as a unit change or standardizing;
- **binned:** a numeric column was cut into a few buckets, coded 0, 1, 2…;
- **recoded:** the same categories under new names or codes, one to one;
- **unknown:** none of these fits.

"Dropped" and "new" columns are decided by the matcher, not here: they are columns with no partner.

Only sketches are available, never raw values.

## The clues the sketch keeps
- **Exact value hashes (bottom-k):** containment says "same values".
- **Rounded levels:** the parent's values hashed after rounding to 1-2-5 steps. Few survive at 32 KiB (Phase 2: 0.196 of 9.21 on average), so don't rely on them alone.
- **19 quantiles (5% to 95%)** of a numeric column: the shape and position of its values.
- **Decimal histogram:** how many decimals the values have. Rounding to 1,000 moves values to "0 decimals, multiples of 1,000".
- **Kind, `n_distinct`, null rate, value patterns** (for text and categories).

## Everyday analogy
Two copies of a school register. One is identical. One lists heights to the nearest 10 cm. One lists heights in inches. One replaced house names with numbers. You can tell which is which from summaries alone: the smallest and largest values, the averages, how many different values there are. You don't need to see every pupil.

## Terms, one line each
- **Containment:** the share of the child's distinct values found in the parent.
- **Quantile:** the value below which a given share of values lies (the median is the 50% quantile).
- **Linear fit:** the best straight line through pairs of points. Here the points are (parent quantile, child quantile).
- **R²:** how well that line fits: 1.0 is perfect.
- **Bijection:** a one-to-one mapping. Every old category has exactly one new name, and no two share one.

## Design options (owner chooses before the contract)
1. **Rules in a fixed order.** Check exact first, then rounded, scaled, binned and recoded. Stop at the first rule that passes its thresholds.
   - Gains: simplest, very easy to explain.
   - Cost: the order decides ties, and one bad threshold early on hides later rules.
2. **Score every hypothesis, pick the best.** Each detector returns a fit score in [0, 1]. The best one wins if it clears a floor; otherwise the result is "unknown". The result also keeps every detector's score as evidence.
   - Gains: no hidden order effects, and the scores become features for Phase 4.
   - Cost: each detector's score must be on a comparable scale.
3. **A learned classifier on sketch features.**
   - Cost: it needs training data and a model, which is Phase 4 work.

**My suggestion is option 2.** It stays explainable, and the per-detector scores feed Phase 4 directly.

A second choice: **noise.** The spec says noise is hard in v1 and reported separately.
- (a) Leave noisy columns as "unknown".
- (b) Add a "noisy" outcome: quantiles agree closely, but almost no exact value is shared.

## Common pitfalls
- **The child is often a sample.** Use containment of child in parent, never Jaccard. Its quantiles are estimates, so compare with a tolerance, never by equality.
- **A rounded copy can look exact.** If the parent already had whole numbers and the child rounds to 1, nothing changed: call it exact.
- **Scaling by 1 with offset 0 is not scaling.** Check exact first, or make a near-identity fit lose to exact.
- **Binned codes look like a small numeric column.** Few distinct small integers, alongside a parent with many distinct values.
- **Recoded categories share no hashes at all.** Low containment alone also fits "unrelated". Require the same number of categories and similar null rates.
- **Missing pieces.** A sketch without quantiles (not numeric) or without rounded levels must not crash a detector. It scores 0.
- **Raw values are never available.** Every detector reads sketches only.
