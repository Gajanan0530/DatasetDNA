# Brief: the column sketch (`datasetdna/fingerprint/column_sketch.py`)

Phase 2, module loop 3. Owner writes the file. Contract: `docs/contracts/column_sketch.md`.

## What it does, in plain words
Loop 2 turned every cell into a salted hash. A column of a million rows is still a million hashes, which is far too big to keep for every table. This module squeezes one column into a small, fixed-size summary: the **column sketch**.

The sketch has to answer one main question later: *how much of column X in table B also appears in column Y of table A?* That is **containment**. It also keeps a few cheap statistics that help match columns and spot transformations.

One column sketch holds:
1. **A value-set sketch of the exact values.** A small sample of the column's hashes, picked so that two columns pick the *same* sample of the values they share.
2. **One more value-set sketch per rounding step** (NUMERIC only, when resolutions are on). The steps come from your `resolution_ladder`. This is how a rounded child still matches its parent.
3. **Plain statistics:** row count, null rate, distinct count, kind, decimals, and the sensitive flag.
4. **NUMERIC only:** 19 quantiles and a decimal-places histogram.
5. **CATEGORICAL and TEXT only:** a value-pattern signature. Each value becomes a "shape" like `Aa` or `A-9`, and the sketch keeps the most common shapes, hashed.

It also has the two estimators that read the sketches: Jaccard and containment.

## Everyday analogy
Two libraries want to know how many books they share, without swapping full catalogues. They agree on one secret rule: "write down only the books whose code, run through our shared scrambler, comes out smallest". Each library sends a short list. Because the rule is the same, a book both libraries own lands on both lists, or on neither. Comparing two short lists then tells you roughly how much the full catalogues overlap.

## Terms, one line each
- **Value set:** the distinct non-missing values of a column. Repeats and row order don't matter.
- **Jaccard:** shared values divided by all values in either set. It's symmetric.
- **Containment of A in B:** shared values divided by A's values. It's not symmetric. A small child inside a big parent has containment near 1, but Jaccard near 0.
- **MinHash:** k slots. Slot i keeps the smallest value of "hash, scrambled with seed i". Two sets agree on a slot with probability equal to their Jaccard.
- **Bottom-k:** keep the k smallest hashes of the set. Two bottom-k sketches cut at the same threshold are matching random samples, so they estimate containment directly.
- **Mixing function (`mix64`):** a fixed scrambler for 64-bit numbers. It gives MinHash k different "orders" cheaply, without k slow BLAKE2b calls.
- **Quantile:** the value below which a given share of the column lies. The 0.5 quantile is the median.

## Design options
1. **MinHash or bottom-k for the value set: you write both** (D-023). The experiment picks one. MinHash is the classic choice. Bottom-k reads containment directly, which suits the ROW_SUBSET case where one set is much bigger. Neither is reliable when the size gap is extreme: a fixed k leaves only a handful of shared samples (see `docs/NEGATIVE_RESULTS.md`).
2. **Exact distinct count vs an estimate:** the canonicalizer already counts distinct values exactly, and storing one number costs nothing. The contract stores the exact count instead of a HyperLogLog-style estimate.
3. **Quantiles without the minimum and maximum:** they keep 5% to 95% in steps of 5%. The minimum and maximum are often one person's single cell, so they are left out on purpose.

## Common pitfalls
- **Overflow in numpy:** `mix64` relies on 64-bit wrap-around. Numpy `uint64` *arrays* wrap silently, which is what you want. Numpy *scalars* warn on overflow, and Python ints never wrap. Work on arrays, or mask Python ints with `& (2**64 - 1)` after every step.
- **Mixing uint64 with a Python int** can turn the array into float64 and silently ruin the hashes. Wrap constants as `np.uint64(...)`.
- **`MISSING_HASH` (0) is not a value.** Drop zeros before sketching, and count distinct values *after* dropping them.
- **Same k and same method on both sides:** the estimators must refuse to compare sketches built differently.
- **Containment is directional:** `estimate_containment(a, b)` is "how much of a is in b". Swapping the arguments changes the answer.
- **Row order must not matter:** a shuffled column must give an identical sketch, down to the last float. Take sets and sorted values, never "the first k rows".
