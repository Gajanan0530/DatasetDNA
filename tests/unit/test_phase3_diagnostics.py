"""Tests for eval/phase3_diagnostics.py on a tiny store."""

from __future__ import annotations

from pathlib import Path

from benchmark.recipes import PairRecipe
from datasetdna.index.store import SketchStore
from eval import phase3_corpus as pc
from tests.owner import import_owner_module
from tests.unit.test_phase3_corpus import load, ref

ts = import_owner_module("datasetdna.fingerprint.table_sketch")
import_owner_module("datasetdna.index.lsh")

from eval import phase3_diagnostics as dg  # noqa: E402


def test_counts_children_and_hidden_copies(tmp_path: Path) -> None:
    pairs = [
        PairRecipe(
            pair_id="p1",
            kind="parent_child",
            edge="PARENT_OF",
            a=ref(),
            b=ref(("drop_columns", {"columns": ["x", "y"]})),  # only the 3-category column left
            family_ids=[],
        )
    ]
    out = pc.build_group(pairs, load, "salt", ts.D3)
    with SketchStore(tmp_path / "s.sqlite") as store:
        for key, sk in out.sketches.items():
            store.put(key, sk, out.meta[key])
        result = dg.evaluate(store, pairs)
    assert result["n_children"] == 1
    assert result["children_with_no_indexable_column"] == 1
    assert result["no_indexable_column_by_pair_kind"] == {"parent_child": 1}
    assert result["n_children_with_hidden_copy"] == 1
    assert result["hidden_copy_changes_indexable_count"] == 0
