"""Phase 3 diagnostics: why some true parents get no score from the candidate index.

Reads the Phase 3 corpus store (train+val only) and counts, over PARENT_OF children:
- children with no indexable column: every column is low-cardinality (the index skips
  those, D-033) or has an empty value sketch, so no query can find their parent;
- children whose hidden-name copy has a different number of indexable columns: the
  canonicalizer reads column names when it infers a column's kind, so names can
  change what is indexed.

Writes `results/phase3_diagnostics.json`, counts only.
"""

from __future__ import annotations

from collections import Counter
from typing import Any

from datasetdna.index.lsh import _is_indexable
from datasetdna.index.store import SketchStore
from datasetdna.logging import configure_logging
from datasetdna.results import write_result
from eval import phase3_corpus as pc

RESULT_NAME = "phase3_diagnostics"


def evaluate(store: SketchStore, pairs: list[Any]) -> dict[str, Any]:
    ids = set(store.ids())
    children = sorted({p.b.key() for p in pairs if p.edge == "PARENT_OF"} & ids)
    no_index = 0
    by_kind: Counter[str] = Counter()
    kind_of = {p.b.key(): p.kind for p in pairs if p.edge == "PARENT_OF"}
    n_hidden = differs = 0
    for child in children:
        n = sum(_is_indexable(c) for c in store.get(child).columns)
        if n == 0:
            no_index += 1
            by_kind[kind_of[child]] += 1
        hidden = child + pc.HIDDEN_SUFFIX
        if hidden in ids:
            n_hidden += 1
            differs += n != sum(_is_indexable(c) for c in store.get(hidden).columns)
    return {
        "n_children": len(children),
        "children_with_no_indexable_column": no_index,
        "share_with_no_indexable_column": round(no_index / len(children), 4) if children else None,
        "no_indexable_column_by_pair_kind": dict(sorted(by_kind.items())),
        "n_children_with_hidden_copy": n_hidden,
        "hidden_copy_changes_indexable_count": differs,
    }


def main() -> None:
    configure_logging()
    with SketchStore(pc.store_path()) as store:
        result = {"splits": list(pc.SPLITS_USED), **evaluate(store, pc.load_pairs())}
    print(write_result(RESULT_NAME, result))


if __name__ == "__main__":
    main()
