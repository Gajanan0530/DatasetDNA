# Contract: `datasetdna/graph/builder.py` (v1.0)

Owner writes the file. Tests: `tests/unit/test_builder.py` and `tests/property/test_builder_props.py`. They are skipped until the file exists; `make test-owner` runs them strictly. Brief: `docs/briefs/builder.md`. Types: `datasetdna/graph/schema.py` (schema v1). Design choices (owner, 2026-12-24, D-064): **A**, the weakest arrow on any cycle goes first, across the whole graph; **B**, `networkx` may be used.

## 1. Purpose
Turn the model's pair verdicts (`Edge`) into a lineage DAG (`Dag`): oriented parent links, undirected related links, links dropped (with the reason), and propagated ancestor confidences.

## 2. Constants
| Name | Value |
|---|---|
| `MIN_RELATED` | `0.5`: default keep threshold on `p_related` (calibrated). |
| `ABS_TOL` | `1e-12`: two confidences this close count as equal (ties), and the tests compare confidences to within it. |

## 3. Function
```python
def build_dag(
    nodes: Sequence[Node],
    edges: Sequence[Edge],
    *,
    min_related: float = MIN_RELATED,
) -> Dag
```
Pure: it doesn't read files, use randomness or change its inputs.

### 3.1 Input checks (`ValueError`, before anything else)
- Two nodes share an `id`.
- An edge names an `a` or `b` that is not a node id.
- Two edges join the same unordered pair (in either order).
- `min_related` is outside `[0, 1]`.

### 3.2 Keep
An edge is **kept** when `p_related >= min_related`. Edges that are not kept leave no trace in the output.

### 3.3 Classify each kept edge
Let `q(x)` be the model's probability that `x` is the parent: `q(a) = p_direction`, `q(b) = 1 - p_direction`.

| `edge_type` | `direction` | Result |
|---|---|---|
| `PARENT_OF` | `A_IS_PARENT` | arrow `a → b`, source `"model"` |
| `PARENT_OF` | `B_IS_PARENT` | arrow `b → a`, source `"model"` |
| `PARENT_OF` | `UNDETERMINED`, both `upload_date`s set and different | arrow from the older to the newer, source `"upload_dates"` |
| `PARENT_OF` | `UNDETERMINED`, otherwise | `UndirectedLink` with `edge_type="PARENT_OF"` |
| `SIBLING` or `UNRELATED` | any | `UndirectedLink` with that `edge_type` |

- An arrow's **confidence** is `p_related * q(parent)`.
- Its `labels` and `evidence` are copied from the edge.
- An `UndirectedLink` has `a < b` (the two ids sorted) and carries `p_related`.

### 3.4 Break cycles
While the arrows contain a cycle:
- take every arrow lying inside a strongly connected component of two or more nodes;
- drop the one with the lowest confidence. Arrows within `ABS_TOL` of the lowest count as tied, and the smallest `(parent, child)` among them goes;
- record it as a `DroppedLink` with `reason="cycle"`.

### 3.5 Transitive reduction
On the acyclic arrows, drop each arrow `u → v` for which another path from `u` to `v`, of two or more arrows, exists. Record each as `DroppedLink(reason="transitive")`, with its confidence. (For a DAG the result is unique, so the order of removal doesn't matter.)

### 3.6 Ancestor links
For every pair `(u, w)` joined by a path of **two or more** kept arrows:
- `confidence` = the largest product of arrow confidences over all such paths;
- `path` = the node ids along that best path, from `u` to `w`. Paths within `ABS_TOL` of the best count as tied, and the smallest `path` tuple among them is reported.

### 3.7 Output
`Dag` with each tuple sorted, so equal inputs give identical outputs:
- `nodes` by `id`;
- `parents` and `dropped` by `(parent, child)`;
- `undirected` by `(a, b)`;
- `ancestors` by `(ancestor, descendant)`.

## 4. Guarantees (tested)
1. **No cycles:** the arrows in `parents` never contain a cycle.
2. **Reachability:** the reduction keeps every "u reaches v" fact the acyclic arrows had (cycle drops aside).
3. **Order-free:** permuting `nodes` or `edges`, or giving an edge as `(b, a)` with `direction` swapped and `p_direction` replaced by `1 - p_direction`, gives the same `Dag`, with confidences equal to within `ABS_TOL`.
4. **Confidence falls along paths:** an ancestor link's confidence is never above that of any arrow on its path.
5. **Everything is accounted for:** each kept edge appears exactly once, as a parent link, a dropped link or an undirected link.

## 5. Not here
Families, roots and siblings (`graph/families.py`, loop 15). Scoring pairs (`graph/pipeline.py`). Storage and JSON export (`graph/storage.py`).

**Why ties use a tolerance:** the same pair can come in either order. Then one arrow's confidence is `p * q` and the other's `p * (1 - (1 - q))`, which can differ in the last bit. Without the tolerance, a tie would break one way for one input order and the other way for the other, and guarantee 3 would fail.

## Changelog
- **v1.0 (2026-12-24):** loop 14; the owner kept the recommended choices A and B.
