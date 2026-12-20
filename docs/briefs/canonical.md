# Brief: the canonicalizer (`datasetdna/canonical/types.py`, `canonicalize.py`)

Phase 2, module loop 1. Owner writes both files. Contract: `docs/contracts/canonical.md`.

## What it does, in plain words
Before two tables can be compared, they must be written the same way. The canonicalizer takes any table and returns a clean, standard version of it, plus a short description of each column. Two copies of the same data then look identical even if one was saved with `1.0` and the other with `1`, or one has `" Paris"` and the other `"Paris"`.

It does four jobs:
1. **Clean each column:** tidy text, turn missing markers like `"?"` into real missing values, and turn numbers stored as text into numbers.
2. **Decide each column's kind:** numeric, categorical, text, boolean, or one of three kinds that get dropped: ID, constant and empty.
3. **Measure decimal precision:** how many decimal places a numeric column really uses. A later phase needs this to spot rounding.
4. **Drop the columns that carry no lineage signal:** IDs (every table gets new ones), constants and empty columns.

## Everyday analogy
Two people copy the same recipe. One writes "1 cup sugar ", the other "1 Cup Sugar". Before you can tell that they copied the same recipe, you rewrite both in one standard form. You keep the case, because a change of case might be a real edit. You also remove the line numbers, because every copy numbers its lines differently. Those line numbers are the ID column.

## Terms, one line each
- **Canonical form:** one agreed way to write a value, so that equal things look equal.
- **NFC:** a Unicode rule that writes "é" one single way. It can also be a plain "e" followed by an accent mark.
- **Missing token:** text that means "no value", such as `"?"` or `"NA"`.
- **Decimal places:** the number of digits after the point a column needs. 2.25 needs 2, and 3.0 needs 0.
- **Low cardinality:** few distinct values (at most 50 here). Such a column's hashed values can be guessed, so it is flagged as sensitive.
- **Idempotent:** doing it twice gives the same result as doing it once.

## Design options for kind inference
1. **Rules over all values (the contract uses this):** look at every non-missing value: is it all numbers, all unique, a 0/1 flag, at most 50 distinct values? It is deterministic, and the answer cannot change when rows are shuffled. It is slower on huge tables, but vectorized pandas keeps that small.
2. **Rules over a sample of rows:** it's faster, but the first 1,000 rows of a shuffled copy differ from the original's. The kind could then flip between parent and child, which breaks the "order-free" rule. Rejected.
3. **Trust the file's dtypes:** it's the simplest, but numbers saved as text stay text, and a whole-number float column (1.0, 2.0) never matches its integer twin. Rejected.

## Common pitfalls
- **Floating point:** `0.1 + 0.2` is not `0.3`. Decimal detection needs a small tolerance. A float32 `0.1` read as float64 is `0.10000000149`; convert it through its shortest text form first.
- **Mixed columns:** an object column holding `1`, `"2"` and `None` must come out the same as a clean integer column.
- **`-0.0`:** it equals `0.0` but would hash differently later. Turn it into `0.0`.
- **The ID rule:** "all values unique" alone would drop a real column like `income`. The contract combines uniqueness with an ID-like name or a run of consecutive integers.
- **pandas 3:** text columns now default to the `str` dtype, not `object`. Check with `pd.api.types.is_string_dtype`.
- **Do not mutate the input frame.** The caller may still need it.
