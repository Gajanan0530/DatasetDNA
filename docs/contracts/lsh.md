# Contract: `datasetdna/index/lsh.py` (v1.0)

Owner writes the file. Tests: `tests/unit/test_lsh.py` and `tests/property/test_lsh_props.py`. They are skipped until the file exists; `make test-owner` runs them strictly. Brief: `docs/briefs/lsh.md`.

## 1. Purpose
A first-pass search over fingerprints. Given a new table's `TableSketch`, return a short, ranked list of indexed tables likely to be related ("suspects"). Tables are added and removed one at a time.

Design choices (D-033):
- an inverted index on each column's exact-value bottom-k hashes;
- exact hashes only;
- IDF weighting;
- sensitive (low-cardinality) columns are skipped.

The index sees fingerprints only, never raw values.

## 2. Types

### `@dataclass(frozen=True) class Suspect`
| Field | Type | Meaning |
|---|---|---|
| `table_id` | `str` | The indexed table. |
| `score` | `float` | Table score (section 4). Greater than 0. |
| `n_columns_hit` | `int` | Query columns whose best column score in this table is greater than 0. |

### `class CandidateIndex`
| Member | Meaning |
|---|---|
| `__init__(self) -> None` | An empty index. |
| `add(self, table_id: str, sketch: TableSketch) -> None` | Index the table (section 3). |
| `remove(self, table_id: str) -> None` | Remove the table and all its postings. |
| `query(self, sketch: TableSketch, limit: int = 25, *, exclude: Collection[str] = ()) -> list[Suspect]` | Ranked suspects (section 4). |
| `__len__(self) -> int` | Number of indexed tables, including tables with no indexed column. |
| `__contains__(self, table_id: object) -> bool` | Whether `table_id` is indexed. |
| `n_columns` (property) `-> int` | Number of indexed columns, over all tables (section 3). |
| `document_frequency(self, h: int) -> int` | Number of indexed columns whose stored hashes include `h`; `0` if none. |

## 3. Adding and removing
An **indexable column** is a `ColumnSketch` with:
- `sensitive == False`, and
- a non-empty `exact.values`.

`add(table_id, sketch)`:
- Raises `ValueError` if `table_id` is already indexed.
- Raises `ValueError` if any column of `sketch` has `exact.method != SketchMethod.BOTTOMK`. The check covers all columns, not only indexable ones. Nothing is added in that case.
- Stores, for every indexable column, its hashes `exact.values`, under the key `(table_id, column.name)`. Column names are unique within one sketch.
- A table with no indexable column is still indexed: it counts in `len()` and `in`, but it is never returned by `query`.
- Each indexable column adds 1 to `n_columns`, and adds 1 to `document_frequency(h)` for each of its hashes `h`.

`remove(table_id)`:
- Raises `KeyError` if `table_id` is not indexed.
- Undoes everything `add` did for that table. A removed `table_id` may be added again.

**Order-free.** After any sequence of adds and removes, the index state (everything visible through the public members) depends only on the set of tables currently indexed, never on the order of operations.

## 4. Query and scoring
Let `N = n_columns` at query time. For a hash `h`:

    idf(h) = log(1 + (N + 1) / (document_frequency(h) + 1))

`log` is the natural log (`math.log`). `idf(h) > 0` always. It is also defined for hashes not in the index (`df = 0`).

**Query columns** are the indexable columns of the query sketch (same rule as section 3), in the sketch's column order. For a query column `q` and an indexed column `c`, both seen as sets of hashes:

    column_score(q, c) = sum(idf(h) for h in q ∩ c) / sum(idf(h) for h in q)

Both sums go over hashes in **ascending order**, so that results are bit-for-bit reproducible. The score is in `[0, 1]`.

For an indexed table `t`:
- `best(q, t)` = the largest `column_score(q, c)` over the indexed columns `c` of `t`, or `0.0` if `t` has none;
- `score(t)` = the sum of `best(q, t)` over the query columns, in query-column order;
- `n_columns_hit(t)` = the number of query columns with `best(q, t) > 0`.

`query(sketch, limit, exclude=...)` returns, as `Suspect` objects:
- only tables with `score(t) > 0`, and not in `exclude`;
- sorted by `score` descending, then `table_id` ascending;
- at most `limit` of them.

Rules:
- Raises `ValueError` if `limit < 1`.
- Raises `ValueError` if a query column has `exact.method != SketchMethod.BOTTOMK`.
- Returns `[]` if the index is empty, or if the query has no indexable column.
- Never changes the index.
- The query sketch need not be indexed. If it is, it is returned like any other table unless its id is in `exclude`.
- Only tables sharing at least one hash with a query column can score above 0. An implementation should touch only those, through the posting lists, and not scan every table. This is not tested for speed, but the scale test (Phase 3) depends on it.

## 5. Invariants
1. **Deterministic:** the same index and query always give the same list, with equal scores.
2. **Order-free:** see section 3. The query results are equal too, scores included.
3. **Self-match:** if a table with at least one indexable column is indexed, querying with its own sketch gives it a score equal to its number of indexable columns (each `best` is `1.0`). No other table can score higher.
4. **Column order of the query does not change** which tables are returned or their `n_columns_hit`. Scores may differ only through float summation order, by at most `1e-9`.
5. **Exact copy:** an indexed column with exactly the same hashes as a query column gives `best = 1.0` for that query column.
6. **One-way:** the index stores only hashes, table ids and column names.

## 6. Edge cases
| Case | Expected |
|---|---|
| Empty index | `query` returns `[]`; `len == 0`; `n_columns == 0`. |
| Duplicate `add` | `ValueError`; the index is unchanged. |
| `remove` of an unknown id | `KeyError`. |
| Table whose columns are all sensitive or empty | Indexed (`len` +1), `n_columns` unchanged, never returned. |
| MinHash column in `add` or `query` | `ValueError`. |
| `limit` larger than the number of matches | All matches are returned. |
| Two tables with equal score | Ordered by `table_id`. |
| `exclude` contains an unknown id | Ignored. |
| Same column name in two tables | Distinct indexed columns, keyed by `(table_id, name)`. |
