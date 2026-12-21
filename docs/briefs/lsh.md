# Brief: the candidate index (`datasetdna/index/lsh.py`)

Phase 3, module loop 5. Owner writes the file. Contract: `docs/contracts/lsh.md` (after the design choice below).

## What it does, in plain words
We will index thousands of tables. When a new table arrives, comparing it carefully with every one of them is too slow. The index does a quick first pass instead. It returns a short list of **suspects**, a few dozen tables that are likely relatives. Only those go on to the careful comparison (the aligner, loops 6 and 7).

The index only sees fingerprints (D3 at 32 KiB, D-031). No raw values exist by then.

It must accept new tables one at a time (**incremental insertion**), without rebuilding everything.

## The key idea
Two columns that share many values tend to share their **smallest hashes**. That is the core of MinHash. Bottom-k keeps a column's k smallest hashes. So if a child column is inside a parent column, the child's smallest hashes are often in the parent's sketch too.

So the index keeps a **posting list** (like the index at the back of a book): for each hash value, the list of (table, column) whose sketch holds it. A query looks up the new table's hashes, counts the hits per table, and returns the tables with the best scores.

## Everyday analogy
A library catalogue lists every book under a few rare keywords. To find books like yours, you look up your own rare keywords and see which books keep coming up. You never read the whole library.

## Terms, one line each
- **Suspect (candidate):** a table the index says is worth a careful look.
- **Recall at K:** how often the true parent is among the top K suspects. This is the number Phase 3 must report.
- **Posting list:** for one hash value, every place it appears.
- **LSH (locality-sensitive hashing):** hashing where similar things are likely to land in the same bucket. A shared smallest hash is one such bucket: two sets share their minimum hash with probability equal to their Jaccard similarity.
- **IDF weighting:** a hit on a hash that many columns share counts less than a hit on a rare one ("weight rare values over common ones", from the spec).

## Design options (owner chooses before the contract)
1. **Inverted index on the bottom-k hashes already stored.**
   - Gains: no extra bytes, simple, easy to explain.
   - Cost: weak when the child is far smaller than the parent. A hit needs the child's smallest hash to be below the parent's cut-off. That only happens when the parent has at most about k times more distinct values than the child, and k is often 16 at 32 KiB.
2. **Classic LSH banding over a new MinHash per column.**
   - Gains: the textbook method, with a tunable similarity threshold.
   - Costs: it measures Jaccard, not containment, so small children are missed here too. It also adds bytes that the 32 KiB budget must pay for.
3. **LSH Ensemble.** It splits indexed columns by size, so that it can search by containment.
   - Gains: built for exactly our question, "is this column inside that one?".
   - Costs: the most complex option, and it also needs an extra MinHash per column.

**My suggestion is option 1.** It works with the fingerprint you already chose, and its limit is easy to measure and explain. The experiment will report recall by size ratio, so the limit is visible. If recall turns out too low, option 3 is the documented next step.

A second, smaller choice: **what to index.**
- (a) exact value hashes only;
- (b) exact plus the row-sketch hashes. Rows found in both tables are strong evidence, but the row sketch is often empty at 32 KiB (Phase 2).

## Common pitfalls
- **Common values flood the index.** A yes/no column holds the same two hashes in thousands of tables. Skip columns marked `sensitive` (low-cardinality), and use IDF weighting.
- **Self-hits.** A table must not be its own suspect, unless the caller asks for it.
- **Ties in the ranking.** Two tables with the same score must come back in a fixed order (for example by table id), or results change between runs.
- **Incremental means order-free.** Inserting tables A then B must give the same index as B then A.
- **Memory.** Thousands of tables × hundreds of columns × 16 hashes is millions of entries. Keep posting lists compact.
- **Removing a table.** Plan for it now, even if it comes later (a hub can delete a dataset).
