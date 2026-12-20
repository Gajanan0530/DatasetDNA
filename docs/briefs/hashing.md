# Brief: salted hashing (`datasetdna/fingerprint/hashing.py`)

Phase 2, module loop 2. Owner writes the file. Contract: `docs/contracts/hashing.md`.

## What it does, in plain words
Fingerprints must never hold real values. So every value is replaced by a **hash**: a 64-bit number computed from the value. Equal values always give equal hashes. Different values almost never do. Nobody can run the hash backwards to get the value.

This module is the one place where values become hashes. Every sketch in loops 3 and 4 is built from these hashes. It does three jobs:
1. **Write each value as exact bytes first**, so `1`, `1.0` and `np.int64(1)` all become the same bytes. A float is written the same way on every computer.
2. **Hash those bytes with a secret salt**, so someone who knows the salt-free hash of "Paris" still can't spot it in our fingerprints.
3. **Hash numbers at several rounding levels** (multi-resolution), so a child whose `income` was rounded to the nearest 1,000 still matches its parent's `income` rounded the same way.

## Everyday analogy
Think of a cloakroom ticket. You hand over your coat (a value) and get a numbered ticket (a hash). The same coat always gets the same number. The number tells a stranger nothing about the coat. The salt is like each cloakroom using its own secret numbering, so tickets from one cloakroom mean nothing in another.

Multi-resolution is like also describing your coat at different levels of detail: "navy wool, size 40", then "navy coat", then just "coat". A blurry photo of your coat can still match at the coarser levels.

## Terms, one line each
- **Hash:** a fixed-size number computed from data. The same input always gives the same number.
- **One-way:** you cannot recover the input from the hash.
- **Salt:** a secret string mixed into every hash, so hashes cannot be looked up in a precomputed table.
- **BLAKE2b:** a fast, standard hash function in Python's `hashlib`. It takes a salt directly as its `key`.
- **Resolution ladder:** the list of rounding steps a numeric column is also hashed at, such as 2, 5, 10, 20, 50 and so on.
- **1-2-5 series:** steps of 1, 2 or 5 times a power of ten. It covers both "round to 1,000" and "round to 500".

## Design options
1. **One hash of the exact value only.** It's the simplest and smallest, but any rounded copy looks completely unrelated. This is design D1 in the experiment.
2. **Hashes at powers of ten only (1, 10, 100 and so on).** It's cheap and catches the benchmark's own rounding. It misses "round to 500" in the golden example: a value rounded to 500 and then to 1,000 is rounded twice, which can land on a different multiple of 1,000.
3. **Hashes on a 1-2-5 ladder (the contract uses this).** It costs three levels per factor of ten, so there are more hashes. It catches 500, 200, 0.5, 0.02 and so on. A cap, 12 levels by default, keeps the size bounded.

## Common pitfalls
- **`True == 1` in Python, and `bool` is a subclass of `int`.** Check for `bool` *before* `int`, or booleans hash like numbers.
- **The same number, different text:** `str(1.0)` is `"1.0"` but `str(1)` is `"1"`. The contract fixes one text form for every number.
- **Rounding must match the benchmark exactly.** Use the same rule as your `round_numeric` in `mutations.py` (half away from zero, then snap to the step's decimals). Otherwise rounded children miss their parents at ties.
- **`-0.0`:** it must hash like `0`.
- **Speed:** hashing value by value in Python costs about a microsecond each. Hash each *distinct* value once, then map the results back to the rows. Columns often repeat values.
- **Salt length:** BLAKE2b accepts a key of at most 64 bytes.
