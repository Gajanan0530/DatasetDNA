"""Phase 6: run the pipeline on real dataset families and score it against the documented list.

    uv run python -m eval.phase6_real_families

Steps (D-056, D-058):
1. Candidate search: the owner's LSH index over the real-family store
   (`eval/phase6_sketch.py`), top ``K`` suspects per table.
2. Pairs scored: every documented within-family pair, plus every candidate pair.
3. Features: the owner's 51 pair features, in sorted-id orientation (A = smaller id).
4. The frozen Phase 4 model (sha checked, D-048) predicts each pair.

Scores, per leakage group (D-055) with a family-level bootstrap:
- family recall: share of documented pairs that are retrieved (one table is in the other's
  top ``K``) and predicted related (calibrated p >= 0.5);
- direction and label on the documented derivations only;
- open edges: candidate pairs outside the list that are predicted related. The top 30
  go to the owner's hand check (`docs/HAND_CHECK.md`, `benchmark/hand_check.yaml`).
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass
from multiprocessing import get_context
from pathlib import Path
from typing import Any

import numpy as np

from benchmark import real_families as rf
from datasetdna.align.column_matcher import match_columns
from datasetdna.config import load_settings
from datasetdna.features.pair_features import FEATURE_NAMES, pair_features
from datasetdna.index.store import SketchStore
from datasetdna.logging import configure_logging, get_logger
from datasetdna.models import evidence as ev
from datasetdna.models import train as tr
from datasetdna.models.relation import EDGE_TYPES, LABELS
from datasetdna.results import stamp, write_result
from eval import metrics as mt
from eval import phase4_features as f4
from eval import phase5_test_run as tr5
from eval import phase6_sketch as s6

log = get_logger(__name__)
RESULT_NAME = "phase6_real_families"
K = 10
N_HAND_CHECK = 30
HAND_CHECK_YAML = Path(rf.__file__).with_name("hand_check.yaml")
HAND_CHECK_MD = Path(__file__).resolve().parents[1] / "docs" / "HAND_CHECK.md"

Pair = tuple[str, str]


def pair_key(a: str, b: str) -> Pair:
    return (a, b) if a < b else (b, a)


# --------------------------------------------------------------------------- candidates


def candidates(store: SketchStore, k: int = K) -> dict[str, list[str]]:
    """Top ``k`` suspects of every table, best first."""
    index = store.build_index()
    out: dict[str, list[str]] = {}
    for tid, sk in store.items():
        out[tid] = [s.table_id for s in index.query(sk, limit=k, exclude={tid})]
    return out


def retrieved(cands: Mapping[str, Sequence[str]], a: str, b: str) -> bool:
    return b in cands.get(a, ()) or a in cands.get(b, ())


def candidate_pairs(cands: Mapping[str, Sequence[str]]) -> set[Pair]:
    return {pair_key(a, b) for a, sus in cands.items() for b in sus}


# --------------------------------------------------------------------------- features


def features_path() -> Path:
    return s6.work_dir() / f"features_{f4.names_hash()}.jsonl"


_STATE: dict[str, Any] = {}


def _init_worker(path: str) -> None:
    _STATE["store"] = SketchStore(path)


def _feature_job(pair: Pair) -> tuple[Pair, list[float]]:
    store: SketchStore = _STATE["store"]
    a, b = store.get(pair[0]), store.get(pair[1])
    feats = pair_features(a, b, match_columns(b, a), match_columns(a, b))
    if tuple(feats) != tuple(FEATURE_NAMES):
        raise RuntimeError("pair_features returned names out of FEATURE_NAMES order")
    return pair, list(feats.values())


def read_features(path: Path) -> dict[Pair, list[float]]:
    out: dict[Pair, list[float]] = {}
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            row = json.loads(line)
            out[(row["a"], row["b"])] = [np.nan if v is None else float(v) for v in row["x"]]
    return out


def build_features(pairs: Iterable[Pair], workers: int) -> dict[Pair, list[float]]:
    """Feature rows for ``pairs`` (cached, appended as they finish)."""
    path = features_path()
    have = read_features(path)
    todo = sorted(set(pairs) - set(have))
    log.info("features_start", extra={"todo": len(todo), "cached": len(have)})
    with path.open("a", encoding="utf-8") as fh:

        def keep(pair: Pair, row: list[float]) -> None:
            have[pair] = row
            x = [f4._encode(v) for v in row]
            fh.write(json.dumps({"a": pair[0], "b": pair[1], "x": x}) + "\n")
            fh.flush()

        if workers <= 1:
            _init_worker(str(s6.store_path()))
            for pair in todo:
                keep(*_feature_job(pair))
        else:
            ctx = get_context("spawn")
            with ctx.Pool(workers, _init_worker, (str(s6.store_path()),)) as pool:
                for pair, row in pool.imap_unordered(_feature_job, todo, chunksize=4):
                    keep(pair, row)
    return have


# --------------------------------------------------------------------------- scoring


@dataclass(frozen=True)
class Scored:
    """One scored pair, in sorted-id orientation (A < B)."""

    a: str
    b: str
    p_related: float
    edge: str
    p_a_is_parent: float
    direction: str
    labels: dict[str, float]


def score_pairs(bundle: tr.Bundle, rows: Mapping[Pair, Sequence[float]]) -> dict[Pair, Scored]:
    pairs = sorted(rows)
    if not pairs:
        return {}
    x = np.array([rows[p] for p in pairs], dtype=np.float64)
    pred = tr.predict(bundle, x)
    out: dict[Pair, Scored] = {}
    for i, (a, b) in enumerate(pairs):
        out[(a, b)] = Scored(
            a=a,
            b=b,
            p_related=float(pred.p_related[i]),
            edge=EDGE_TYPES[int(np.argmax(pred.p_edge[i]))],
            p_a_is_parent=float(pred.p_direction[i]),
            direction=pred.direction[i],
            labels={lab: float(pred.p_labels[i, j]) for j, lab in enumerate(LABELS)},
        )
    return out


def oriented_direction(s: Scored, parent: str) -> str:
    """The model's call, relative to the documented parent: right, wrong or abstain."""
    if s.direction == "UNDETERMINED":
        return "UNDETERMINED"
    said_parent = s.a if s.direction == "A_IS_PARENT" else s.b
    return "A_IS_PARENT" if said_parent == parent else "B_IS_PARENT"


def _rate(xs: np.ndarray) -> float | None:
    return float(np.mean(xs)) if xs.size else None


def ci_rate(flags: np.ndarray, groups: Sequence[str], seed: int) -> dict[str, Any]:
    if not flags.size:
        return {"value": None, "ci95": [None, None], "n_valid": 0}
    return tr5.ci(lambda i: _rate(flags[i]), groups, seed)


def family_block(
    fams: rf.RealFamilies,
    group_of: Mapping[str, str],
    scored: Mapping[Pair, Scored],
    cands: Mapping[str, Sequence[str]],
    sketched: set[str],
    seed: int,
) -> dict[str, Any]:
    """Recall on documented pairs, overall and per leakage group, plus per family."""
    rows: list[dict[str, Any]] = []
    unsketched = 0
    for f in fams.families:
        for a, b in f.pairs():
            if a not in sketched or b not in sketched:
                unsketched += 1
                continue
            s = scored[(a, b)]
            rows.append(
                {
                    "family": f.id,
                    "group": group_of[f.id],
                    "retrieved": retrieved(cands, a, b),
                    "related": s.p_related >= 0.5,
                    "edge": s.edge,
                }
            )

    def block(sel: list[dict[str, Any]]) -> dict[str, Any]:
        groups = [r["family"] for r in sel]
        ret = np.array([r["retrieved"] for r in sel], dtype=bool)
        rel = np.array([r["related"] for r in sel], dtype=bool)
        per_family: dict[str, list[bool]] = {}
        for r in sel:
            per_family.setdefault(r["family"], []).append(r["retrieved"] and r["related"])
        macro = [float(np.mean(v)) for v in per_family.values()]
        return {
            "n_pairs": len(sel),
            "n_families": len(per_family),
            "found": ci_rate(ret & rel, groups, seed),
            "retrieved_at_k": ci_rate(ret, groups, seed),
            "predicted_related": ci_rate(rel, groups, seed),
            "family_macro_found": round(float(np.mean(macro)), 4) if macro else None,
            "edge_types": dict(sorted(Counter(r["edge"] for r in sel).items())),
        }

    out: dict[str, Any] = {"all": block(rows), "unsketched_pairs": unsketched, "by_group": {}}
    for g in rf.LEAKAGE_GROUPS:
        out["by_group"][g] = block([r for r in rows if r["group"] == g])
    per: dict[str, dict[str, Any]] = {}
    for f in fams.families:
        sel = [r for r in rows if r["family"] == f.id]
        per[f.id] = {
            "group": group_of[f.id],
            "n_pairs": len(sel),
            "found": sum(r["retrieved"] and r["related"] for r in sel),
            "retrieved": sum(r["retrieved"] for r in sel),
            "related": sum(r["related"] for r in sel),
        }
    out["per_family"] = per
    return out


def derivation_block(
    fams: rf.RealFamilies,
    group_of: Mapping[str, str],
    scored: Mapping[Pair, Scored],
    sketched: set[str],
) -> dict[str, Any]:
    """Direction (and the named label) on documented parent -> child steps only."""
    items: list[dict[str, Any]] = []
    for f in fams.families:
        for d in f.derivations:
            if d.parent not in sketched or d.child not in sketched:
                continue
            s = scored[pair_key(d.parent, d.child)]
            call = oriented_direction(s, d.parent)
            items.append(
                {
                    "family": f.id,
                    "group": group_of[f.id],
                    "parent": d.parent,
                    "child": d.child,
                    "label": d.label,
                    "edge": s.edge,
                    "p_related": round(s.p_related, 4),
                    "direction": call,
                    "p_label": None if d.label is None else round(s.labels[d.label], 4),
                }
            )
    dec = [i["direction"] for i in items]
    ds = mt.direction_scores(dec, ["A_IS_PARENT"] * len(dec)) if dec else None
    labelled = [i for i in items if i["label"] is not None]
    return {
        "n": len(items),
        "decided": ds.decided if ds else 0,
        "accuracy": round(ds.accuracy, 4) if ds and ds.accuracy is not None else None,
        "abstain_rate": round(ds.abstain_rate, 4) if ds and ds.abstain_rate is not None else None,
        "label_hits": sum((i["p_label"] or 0.0) >= 0.5 for i in labelled),
        "n_labelled": len(labelled),
        "items": items,
    }


def open_edges(
    scored: Mapping[Pair, Scored],
    documented: set[Pair],
    cand: set[Pair],
    excluded: set[Pair],
    n: int = N_HAND_CHECK,
) -> tuple[dict[str, Any], list[Scored]]:
    """Candidate pairs outside the documented list: how many look related, and the top ``n``
    by calibrated confidence (precision@n is over the ranking, whatever the scores)."""
    pool = [scored[p] for p in sorted(cand - documented - excluded)]
    related = [s for s in pool if s.p_related >= 0.5]
    top = sorted(pool, key=lambda s: (-s.p_related, s.a, s.b))[:n]
    return {
        "n_candidate_pairs": len(pool),
        "predicted_related": len(related),
        "share_predicted_related": round(len(related) / len(pool), 4) if pool else None,
        "hand_check_size": len(top),
        "hand_check_predicted_related": sum(s.p_related >= 0.5 for s in top),
    }, top


def name_reliance(
    rows: Mapping[Pair, Sequence[float]],
    scored: Mapping[Pair, Scored],
    documented: set[Pair],
    min_containment: float = 0.9,
) -> dict[str, Any]:
    """Documented pairs whose values largely match: called related, by column-name overlap.

    Splits on ``name_jaccard`` (share of column names shared): < 0.2, 0.2 to 0.8, >= 0.8.
    """
    i_ab = FEATURE_NAMES.index("ab_containment_wmean")
    i_ba = FEATURE_NAMES.index("ba_containment_wmean")
    i_nm = FEATURE_NAMES.index("name_jaccard")
    bins: dict[str, list[bool]] = {"names_lt_0.2": [], "names_0.2_to_0.8": [], "names_ge_0.8": []}
    for p in sorted(documented & set(rows)):
        x = rows[p]
        cont = np.nanmax([x[i_ab], x[i_ba]]) if not np.isnan([x[i_ab], x[i_ba]]).all() else 0.0
        if cont < min_containment:
            continue
        nm = x[i_nm]
        key = "names_lt_0.2" if nm < 0.2 else "names_ge_0.8" if nm >= 0.8 else "names_0.2_to_0.8"
        bins[key].append(scored[p].p_related >= 0.5)
    return {
        "min_value_containment": min_containment,
        **{k: {"n": len(v), "called_related": int(sum(v))} for k, v in bins.items()},
    }


def excluded_pairs(fams: rf.RealFamilies) -> set[Pair]:
    """Pairs inside an `excluded` group: neither truth nor hand-check material."""
    return {pair_key(a, b) for ex in fams.excluded for a in ex.members for b in ex.members if a < b}


# --------------------------------------------------------------------------- hand check


def hand_check_md(
    top: Sequence[Scored], names: Mapping[str, Mapping[str, Any]], reasons: Sequence[str]
) -> str:
    lines = [
        "# Hand check of the top predicted edges (Phase 6)",
        "",
        "Generated by `eval/phase6_real_families.py`. These are the 30 candidate pairs that the",
        "frozen model scores most related, among pairs that are **not** in",
        "`benchmark/real_families.yaml`. Some score below 50%: precision@30 is over the",
        "ranking. Evidence is aggregate only (column names, counts, feature values); no cell",
        "values.",
        "",
        "**What to do:** for each edge, open both links, read the descriptions, and write your",
        "verdict in `benchmark/hand_check.yaml`: `related: yes | no | unsure`, and `parent:`",
        "the parent's id if a source says which came first. Add a short `note` with the",
        "reason. `unsure` is counted separately, never as right.",
        "",
    ]
    for rank, (s, why) in enumerate(zip(top, reasons, strict=True), start=1):
        lines.append(f"## {rank}. {s.a} and {s.b}")
        lines.append("")
        for t in (s.a, s.b):
            m = names[t]
            lines.append(
                f"- **{t}** {m['name']}: {m['n_rows']} rows x {m['n_cols']} columns. "
                f"Source: {m['source_url']}"
            )
        lines.append(
            f"- Model: related {ev.pct(s.p_related)}, most likely {s.edge}, "
            f"direction {s.direction} (A = {s.a})."
        )
        lines.append(f"- Evidence: {why}")
        lines.append("")
    return "\n".join(lines)


def hand_check_template(top: Sequence[Scored]) -> str:
    lines = [
        "# Owner's verdicts on the Phase 6 hand check (docs/HAND_CHECK.md). Data only.",
        "# related: yes | no | unsure    parent: <id> or null    note: why",
        "edges:",
    ]
    for s in top:
        lines += [
            f"  - a: {s.a}",
            f"    b: {s.b}",
            "    related: null",
            "    parent: null",
            '    note: ""',
        ]
    return "\n".join(lines) + "\n"


# --------------------------------------------------------------------------- run


def score_model(
    bundle: tr.Bundle,
    fams: rf.RealFamilies,
    rows: Mapping[Pair, Sequence[float]],
    cands: Mapping[str, Sequence[str]],
    sketched: set[str],
    seed: int,
) -> tuple[dict[str, Any], dict[Pair, Scored], list[Scored]]:
    split = rf.load_base_split()
    group_of = {f.id: rf.leakage_group(f.members, split) for f in fams.families}
    scored = score_pairs(bundle, rows)
    documented = fams.documented_pairs()
    open_block, top = open_edges(scored, documented, candidate_pairs(cands), excluded_pairs(fams))
    body = {
        "families": family_block(fams, group_of, scored, cands, sketched, seed),
        "derivations": derivation_block(fams, group_of, scored, sketched),
        "open_edges": open_block,
        "name_reliance": name_reliance(rows, scored, documented),
    }
    return body, scored, top


def run(workers: int, write_hand_check: bool = True) -> dict[str, Any]:
    settings = load_settings()
    tr5.check_bundle(tr5.bundle_path())
    bundle = tr.load(tr5.bundle_path())
    fams = rf.load_families()
    tables = s6.load_tables()
    with SketchStore(s6.store_path()) as store:
        sketched = set(store.ids())
        cands = candidates(store, K)
    pairs = {p for p in fams.documented_pairs() if p[0] in sketched and p[1] in sketched}
    pairs |= candidate_pairs(cands)
    rows = build_features(pairs, workers)
    rows = {p: rows[p] for p in pairs}
    body, scored, top = score_model(bundle, fams, rows, cands, sketched, settings.seed)

    if write_hand_check:
        x = np.array([rows[(s.a, s.b)] for s in top], dtype=np.float64)
        evid = ev.explain(bundle, x) if len(top) else []
        reasons = ["; ".join(r.text for r in e.related_for) or "none listed" for e in evid]
        names = {t: asdict(i) for t, i in tables.items()}
        HAND_CHECK_MD.write_text(hand_check_md(top, names, reasons), encoding="utf-8")
        if not HAND_CHECK_YAML.exists():
            HAND_CHECK_YAML.write_text(hand_check_template(top), encoding="utf-8")

    preds = {f"{a}|{b}": asdict(s) for (a, b), s in sorted(scored.items())}
    (s6.work_dir() / "predictions_phase4.json").write_text(
        json.dumps(preds, sort_keys=True), encoding="utf-8"
    )
    n_ok = sum(i.status == "ok" for i in tables.values())
    payload = {
        "model": {"bundle_sha256": tr5.FROZEN_BUNDLE_SHA, "threshold": bundle.threshold},
        "index": {
            "tables": len(sketched),
            "family_tables_listed": len(fams.members()),
            "family_tables_sketched": len(set(fams.members()) & sketched),
            "tables_recorded_ok": n_ok,
            "k": K,
            "pairs_scored": len(rows),
        },
        **body,
    }
    write_result(RESULT_NAME, payload, provenance=stamp())
    return payload


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args(argv)
    configure_logging()
    out = run(args.workers)
    fam = out["families"]["by_group"]
    for g, b in fam.items():
        print(g, b["n_families"], "families", b["n_pairs"], "pairs, found", b["found"]["value"])
    print("derivations", out["derivations"]["accuracy"], out["derivations"]["abstain_rate"])
    print("open edges related", out["open_edges"]["predicted_related"])


if __name__ == "__main__":
    main()
