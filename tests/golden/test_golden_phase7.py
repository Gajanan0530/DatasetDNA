"""Golden example, Phase 7: the lineage graph (spec: Phase 7 exit gate, D-062).

The gate: from the golden tables, A is the root, B and D are its children, and B and
D are siblings. The graph is built end to end: sketches in a store, LSH candidates,
the frozen model's verdicts (`graph/pipeline.py`), then the owner's `build_dag` and
`build_families`, with the golden upload years as dates.

Per D-062 the gate runs on A, B, D and E. With the false friend C included the frozen
model links C to A and D (the known limit in D-048); that case is a strict xfail, so
it shows up in every run and turns red the day it starts passing.

Needs the frozen bundle (gitignored); skipped where it is missing, as on CI.
"""

from __future__ import annotations

import datetime as dt
import itertools
import re
from collections.abc import Iterable
from typing import Any

import pytest

from datasetdna.graph import pipeline as gp
from datasetdna.graph.schema import Graph
from datasetdna.graph.storage import export_json
from datasetdna.index.store import SketchStore
from tests.golden.generate import build_golden
from tests.owner import import_owner_module

pytestmark = pytest.mark.owner_pending
gb = import_owner_module("datasetdna.graph.builder")
gf = import_owner_module("datasetdna.graph.families")

from tests.golden import test_golden_phase4 as g4  # noqa: E402  (after the owner-module checks)
from tests.golden.test_golden_phase4 import bundle  # noqa: E402, F401  (the frozen-bundle fixture)


@pytest.fixture(scope="module")
def golden() -> Any:
    return build_golden()


@pytest.fixture(scope="module")
def sketches(golden: Any) -> dict[str, Any]:
    return {name: g4._sketch(df) for name, df in golden.tables.items()}


def build(names: Iterable[str], golden: Any, sketches: dict[str, Any], model: Any) -> Graph:
    names = sorted(names)
    store = SketchStore(":memory:")
    for n in names:
        store.put(n, sketches[n], {"name": n, "upload_date": f"{golden.upload_year[n]}-06-01"})
    pairs = gp.candidate_pairs(store)
    edges = gp.score_edges(model, {n: sketches[n] for n in names}, pairs)
    dag = gb.build_dag(gp.nodes_from_store(store), edges)
    return Graph.combine(dag, gf.build_families(dag))


@pytest.fixture(scope="module")
def gate_graph(golden: Any, sketches: dict[str, Any], bundle: Any) -> Graph:  # noqa: F811
    return build("ABDE", golden, sketches, bundle)


def _shape(g: Graph) -> dict[str, Any]:
    return {
        "arrows": sorted((p.parent, p.child) for p in g.parents),
        "families": {f.id: (f.members, f.roots, f.has_clear_root) for f in g.families},
        "siblings": sorted((s.a, s.b, s.reason) for s in g.siblings),
    }


def test_gate_a_is_root_b_and_d_are_children_and_siblings(gate_graph: Graph) -> None:
    s = _shape(gate_graph)
    assert s["arrows"] == [("A", "B"), ("A", "D")]
    assert s["families"]["fam:A"] == (("A", "B", "D"), ("A",), True)
    assert ("B", "D", "common_parent") in s["siblings"]


def test_gate_e_is_alone(gate_graph: Graph) -> None:
    fam_e = next(f for f in gate_graph.families if "E" in f.members)
    assert fam_e.members == ("E",)
    assert not any("E" in (u.a, u.b) for u in gate_graph.undirected)


def test_gate_links_carry_labels_and_dates_are_metadata_only(gate_graph: Graph) -> None:
    links = {(p.parent, p.child): p for p in gate_graph.parents}
    assert links[("A", "B")].direction_source == "model"
    assert {"ROW_SUBSET"} <= set(links[("A", "B")].labels)
    assert {"ROW_SUBSET"} <= set(links[("A", "D")].labels)
    assert {n.id: n.upload_date for n in gate_graph.nodes}["A"] == dt.date(2019, 6, 1)


def test_gate_graph_export_round_trips(gate_graph: Graph) -> None:
    assert Graph.model_validate_json(export_json(gate_graph)) == gate_graph


@pytest.mark.xfail(strict=True, reason="known limit D-048: the frozen model links false friend C")
def test_with_false_friend_c_the_gate_still_holds(
    golden: Any,
    sketches: dict[str, Any],
    bundle: Any,  # noqa: F811
) -> None:
    g = build("ABCDE", golden, sketches, bundle)
    s = _shape(g)
    assert s["arrows"] == [("A", "B"), ("A", "D")]
    assert s["families"]["fam:A"] == (("A", "B", "D"), ("A",), True)
    assert s["families"]["fam:C"] == (("C",), ("C",), True)


def test_graph_export_has_no_cell_values(gate_graph: Graph, golden: Any) -> None:
    """Spec privacy test, extended to the graph export: no text cell, and no row tuple."""
    text = export_json(gate_graph)
    for name, df in golden.tables.items():
        strings = {str(v) for col in df.select_dtypes(exclude="number") for v in df[col]}
        assert not {s for s in strings if re.search(rf"\b{re.escape(s)}\b", text)}, name
        # a row-level tuple: two cell values of one row, side by side in the text
        for row in df.head(200).itertuples(index=False):
            cells = [str(v) for v in row]
            for x, y in itertools.pairwise(cells):
                assert f"{x}, {y}" not in text and f'"{x}","{y}"' not in text, name
