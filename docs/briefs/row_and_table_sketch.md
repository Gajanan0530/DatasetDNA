# Brief: the row sketch and the table sketch (`datasetdna/fingerprint/row_sketch.py`, `table_sketch.py`)

Phase 2, module loop 4, the last loop of Phase 2. Owner writes both files. Contracts: `docs/contracts/row_sketch.md` and `docs/contracts/table_sketch.md`.

## What they do, in plain words
Column sketches answer "do these two columns share values?". They can't answer "do these two tables share *rows*?". Two tables can share every column's values and still have no row in common, like the golden false friend C.

**The row sketch** keeps a small sample of whole rows, as hashes. The trick is *how* rows are picked. A row is picked by its own content, never by its position. So a parent and its child pick the same rows, even after the child was shuffled, sampled or lost some columns.

**The table sketch** is the whole fingerprint of one table: every column sketch, plus the row sketch, inside the size budget (32 KiB by default, D-025). If the table is too big, it shrinks the sketches step by step, in a fixed order (D-029).

## How a row gets picked
1. Each cell gets an **anchor hash**. For text and booleans, it's the cell's normal hash. For numbers, the value is first rounded to 2 significant figures: 12,345 becomes 12,000. Most roundings in a child leave that unchanged, so a rounded child still picks the same rows (D-028).
2. Only **anchor columns** take part: kept columns that are not low-cardinality. A yes/no column would pick half the table at once.
3. A row's **score** is the smallest scrambled anchor hash among its cells.
4. Keep every row whose score is below a threshold. The threshold comes from a rate (D2's "anchor rows") or from a maximum row count (D3's "threshold rows").

Why this survives a dropped column: the child's row has fewer cells, so its minimum can only go **up**. If the child kept a row, the parent's score for that row is at most as high, so the parent kept it too.

## Everyday analogy
A school photo is taken of every pupil whose birthday is in the first week of January. Move pupils to another class, or take away their school bags, and the same pupils still qualify. The rule depends on the pupil, not on where they sit.

## Terms, one line each
- **Anchor hash:** the hash used to pick rows. It's coarse for numbers, so rounding doesn't change it.
- **Score:** the smallest mixed anchor hash in a row. Lower means more likely to be picked.
- **Threshold:** keep rows with score at or below it. It's stored, so two sketches can be cut at the same point, just like bottom-k.
- **Row containment:** the share of the child's rows that also appear in the parent.
- **Column map:** which child column corresponds to which parent column. For now, matching names. The Phase 3 aligner will supply it later.
- **Budget:** the most bytes one table's fingerprint may use.

## Design options (already chosen by the owner)
1. **Row hashes (D-028):** exact only, coarse only, or both. The owner chose **both**. Rows are picked on coarse hashes, and stored with both kinds. Matching uses exact hashes, or coarse ones for columns marked as transformed.
2. **Over budget (D-029):** shrink then flag, or shrink then drop columns. The owner chose **shrink then flag**. A table that still doesn't fit keeps every column, with `over_budget = True`.

## Common pitfalls
- **Ties.** Many rows can share a score, for example every row whose smallest cell is age 37. A cut must never split a tie. That's why the threshold is "one below the first score that doesn't fit".
- **Rows with no anchor cell** (all anchor cells missing) get no score and are never picked.
- **Order-free output:** sort the kept rows by score, then by their hashes, never by row position.
- **Speed in `sketch_table`:** building every column sketch again at each shrink step is slow. Two of your loop 3 properties help: a smaller bottom-k is a prefix of a larger one, and so is a smaller MinHash. The rounding ladder is also kept finest-first.
- **Floats near powers of ten:** read the exponent from the number's text (contract section 3), not from `math.log10`, so that 1000 is never treated as 999.999.
