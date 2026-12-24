"""Phase 7 report: the lineage graph built from the Phase 6 real-family verdicts.

No new scoring. It reads the frozen model's verdicts from Phase 6 (`predictions_phase4.json`
in the Phase 6 work folder), keeps the pairs the LSH search retrieved (top 10 per
table, as the live pipeline would), builds the graph with the owner's `build_dag`
and `build_families`, and compares it with `benchmark/real_families.yaml`:

- **families:** is each documented family whole (all members in one graph family),
  split, and how many other tables joined it;
- **documented steps:** is each documented parent-to-child step an arrow the right
  way, the wrong way, a longer path, undirected, or missing;
- **graph shape:** family sizes, clear roots, dropped arrows, where directions came from.

It runs twice: with the model's direction only, and with the upload-date tiebreak
(D-062). Dates are hub metadata: OpenML `upload_date` (fetched once, metadata only,
cached in the work folder); UCI tables have none here. Description only: nothing is
tuned on it (D-059).

Writes `results/phase7_graph_real_families.json`.
"""

from __future__ import annotations

import argparse
import datetime as dt
import importlib
import json
from collections import Counter
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import networkx as nx

from benchmark import real_families as rf
from datasetdna.config import load_settings
from datasetdna.graph.schema import Edge, Graph, Node
from datasetdna.logging import get_logger
from datasetdna.models.relation import LABELS
from datasetdna.results import stamp, write_result

RESULT_NAME = "phase7_graph_real_families"
LABEL_MIN = 0.5
log = get_logger(__name__)

Pair = tuple[str, str]


def work_dir() -> Path:
    return load_settings().data_cache_dir / "experiments" / "phase7"


def dates_path() -> Path:
    return work_dir() / "openml_upload_dates.json"


# --------------------------------------------------------------------------- inputs


def edge_from_prediction(p: Mapping[str, Any]) -> Edge:
    """A Phase 6 `Scored` record (as JSON) as a schema-v1 `Edge`."""
    kind = p["edge"]
    labels = (
        tuple(lab for lab in LABELS if p["labels"].get(lab, 0.0) >= LABEL_MIN)
        if kind == "PARENT_OF"
        else ()
    )
    return Edge.model_validate(
        {
            "a": p["a"],
            "b": p["b"],
            "p_related": p["p_related"],
            "edge_type": kind,
            "direction": p["direction"],
            "p_direction": p["p_a_is_parent"],
            "labels": labels,
        }
    )


def nodes_from_tables(tables: Mapping[str, Any], dates: Mapping[str, str] | None) -> list[Node]:
    out = []
    for tid, t in sorted(tables.items()):
        if t.status != "ok":
            continue
        raw = (dates or {}).get(tid)
        out.append(
            Node(
                id=tid,
                hub=t.hub,
                name=t.name,
                n_rows=t.n_rows,
                n_cols=t.n_cols,
                upload_date=dt.date.fromisoformat(raw[:10]) if raw else None,
            )
        )
    return out


# --------------------------------------------------------------------------- comparison


def family_outcomes(fams: rf.RealFamilies, graph: Graph) -> dict[str, Any]:
    """Per documented family: whole or split, and how many other tables joined it."""
    where = {m: f.id for f in graph.families for m in f.members}
    size = {f.id: len(f.members) for f in graph.families}
    per: dict[str, Any] = {}
    for fam in fams.families:
        members = [m for m in fam.members if m in where]
        homes = sorted({where[m] for m in members})
        others = sum(size[h] for h in homes) - len(members)
        per[fam.id] = {
            "members": len(members),
            "graph_families": len(homes),
            "whole": len(homes) == 1 and len(members) > 1,
            "other_tables_joined": others,
        }
    n = len(per)
    return {
        "n_families": n,
        "whole": sum(v["whole"] for v in per.values()),
        "whole_and_alone": sum(v["whole"] and v["other_tables_joined"] == 0 for v in per.values()),
        "split": sum(v["graph_families"] > 1 for v in per.values()),
        "per_family": per,
    }


def step_outcome(graph: Graph, parent: str, child: str) -> str:
    arrows = {(p.parent, p.child) for p in graph.parents}
    g: nx.DiGraph[str] = nx.DiGraph()
    g.add_nodes_from(n.id for n in graph.nodes)
    g.add_edges_from(arrows)
    if (parent, child) in arrows:
        return "arrow"
    if (child, parent) in arrows:
        return "reversed"
    if parent in g and child in g and nx.has_path(g, parent, child):
        return "path"
    if parent in g and child in g and nx.has_path(g, child, parent):
        return "reversed_path"
    if any({u.a, u.b} == {parent, child} for u in graph.undirected):
        return "undirected"
    same = {f.id for f in graph.families if parent in f.members} & {
        f.id for f in graph.families if child in f.members
    }
    return "same_family" if same else "missing"


STEP_OUTCOMES = (
    "arrow",
    "path",
    "reversed",
    "reversed_path",
    "undirected",
    "same_family",
    "missing",
)


def derivation_outcomes(fams: rf.RealFamilies, graph: Graph) -> dict[str, Any]:
    items = [
        {
            "family": fam.id,
            "parent": d.parent,
            "child": d.child,
            "outcome": step_outcome(graph, d.parent, d.child),
        }
        for fam in fams.families
        for d in fam.derivations
    ]
    counts = Counter(i["outcome"] for i in items)
    return {"n": len(items), "counts": {k: counts.get(k, 0) for k in STEP_OUTCOMES}, "items": items}


def graph_shape(graph: Graph) -> dict[str, Any]:
    sizes = Counter(len(f.members) for f in graph.families)
    multi = [f for f in graph.families if len(f.members) > 1]
    return {
        "tables": len(graph.nodes),
        "families_with_2_or_more": len(multi),
        "clear_roots_among_them": sum(f.has_clear_root for f in multi),
        "largest_family": max((len(f.members) for f in graph.families), default=0),
        "family_sizes": {str(k): sizes[k] for k in sorted(sizes)},
        "arrows": len(graph.parents),
        "arrows_by_direction_source": dict(Counter(p.direction_source for p in graph.parents)),
        "undirected": len(graph.undirected),
        "dropped": dict(Counter(d.reason for d in graph.dropped)),
        "siblings": dict(Counter(s.reason for s in graph.siblings)),
    }


# --------------------------------------------------------------------------- run


def fetch_openml_dates(ids: Sequence[str]) -> dict[str, str]:
    """OpenML upload dates (metadata only), cached; fetches only the missing ones."""
    from benchmark.openml_source import HttpClient, describe

    path = dates_path()
    have: dict[str, str] = json.loads(path.read_text("utf-8")) if path.exists() else {}
    todo = [i for i in ids if i.startswith("openml:") and i not in have]
    if todo:
        client = HttpClient()
        for tid in todo:
            have[tid] = str(describe(client, int(tid.split(":")[1])).get("upload_date", ""))
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(have, indent=1, sort_keys=True), encoding="utf-8")
        log.info("openml_dates_fetched", extra={"n": len(todo)})
    return have


def build_graph(nodes: Sequence[Node], edges: Sequence[Edge]) -> Graph:
    # The owner's modules (loops 14 and 15), loaded at run time so this file type-checks
    # before they exist.
    gb: Any = importlib.import_module("datasetdna.graph.builder")
    gf: Any = importlib.import_module("datasetdna.graph.families")
    dag = gb.build_dag(nodes, edges)
    return Graph.combine(dag, gf.build_families(dag))


def run(offline: bool = False) -> dict[str, Any]:
    from datasetdna.index.store import SketchStore
    from eval import phase6_real_families as p6
    from eval import phase6_sketch as s6

    fams = rf.load_families()
    tables = s6.load_tables()
    preds = json.loads((s6.work_dir() / "predictions_phase4.json").read_text("utf-8"))
    store = SketchStore(s6.store_path())
    cand = p6.candidate_pairs(p6.candidates(store, p6.K))
    edges = [
        edge_from_prediction(p) for k, p in sorted(preds.items()) if tuple(k.split("|")) in cand
    ]
    ok = [t for t, i in tables.items() if i.status == "ok"]
    dates = (
        json.loads(dates_path().read_text("utf-8")) if offline else fetch_openml_dates(sorted(ok))
    )
    out: dict[str, Any] = {
        "inputs": {
            "verdicts_used": len(edges),
            "pairs_scored_in_phase6": len(preds),
            "tables": len(ok),
            "tables_with_upload_date": sum(bool(dates.get(t)) for t in ok),
        }
    }
    for name, use in (("model_direction_only", None), ("with_upload_dates", dates)):
        g = build_graph(nodes_from_tables(tables, use), edges)
        out[name] = {
            "graph": graph_shape(g),
            "families": family_outcomes(fams, g),
            "documented_steps": derivation_outcomes(fams, g),
        }
    return out


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0] if __doc__ else None)
    parser.add_argument("--offline", action="store_true", help="use cached upload dates only")
    args = parser.parse_args(argv)
    write_result(RESULT_NAME, run(args.offline), provenance=stamp())
    print(f"wrote {RESULT_NAME}")


if __name__ == "__main__":
    main()
