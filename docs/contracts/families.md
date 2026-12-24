# Contract: `datasetdna/graph/families.py` (v1.0)

Owner writes the file. Tests: `tests/unit/test_families.py` and `tests/property/test_families_props.py`. They are skipped until the file exists; `make test-owner` runs them strictly. Brief: `docs/briefs/families.md`. Types: `datasetdna/graph/schema.py` (schema v1). Design choices (owner, 2026-12-24, D-065): **A**, a lone table is a family of one; **B**, the family id is `"fam:"` plus the smallest member id.

## 1. Purpose
From a `Dag` (`graph/builder.py`), find the families, their roots and the sibling pairs.

## 2. Function
```python
def build_families(dag: Dag) -> Families
```
Pure. The input is trusted to come from `build_dag`: acyclic arrows, and ids that appear in `dag.nodes`. A link naming a table not in `dag.nodes` raises `ValueError`.

### 2.1 Families
- Link graph: undirected, over `dag.nodes`, with one link per entry of `dag.parents` and of `dag.undirected`. `dag.dropped` and `dag.ancestors` are not used.
- One `Family` per connected component, lone tables included (choice A):
  - `members`: the component's ids, sorted;
  - `id`: `"fam:" + members[0]` (choice B);
  - `roots`: the members with no incoming arrow in `dag.parents`, sorted;
  - `has_clear_root`: `True` when there is exactly one root. (Then every other member is below it through arrows: the arrows are acyclic, so following parents up from any member ends at a root, and there is only one.)
- `families` is sorted by `id`. Every node is in exactly one family.

### 2.2 Siblings
For each unordered pair of distinct tables `{x, y}`, stored with `a < b`:
- **`common_parent`:** some table `p` has arrows `p → x` and `p → y` in `dag.parents`. `confidence` = the largest `conf(p → x) * conf(p → y)` over all such `p`.
- **`model_sibling`:** otherwise, if `dag.undirected` holds a link for `{x, y}` with `edge_type == "SIBLING"`. `confidence` = that link's `p_related`.
- At most one `SiblingPair` per pair. `siblings` is sorted by `(a, b)`.

## 3. Guarantees (tested)
1. **Partition:** the families' members cover every node exactly once.
2. **Components:** two tables share a family exactly when the link graph joins them.
3. **Roots:** a root has no parent; every family has at least one root (the arrows are acyclic).
4. **Siblings are not ancestor and descendant:** for a reduced DAG, no sibling pair has one table reachable from the other by arrows.
5. **Order-free:** shuffling the tuples of the input `Dag` gives the same `Families`.

## 4. Not here
Orienting, cycle breaking and reduction (`graph/builder.py`). Storage (`graph/storage.py`).

## Changelog
- **v1.0 (2026-12-24):** loop 15; the owner kept the recommended choices A and B. A clear root is exactly one root (the reachability condition was redundant).
