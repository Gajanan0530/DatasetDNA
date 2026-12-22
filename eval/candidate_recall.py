"""Phase 3 experiment: candidate recall@K of the owner's index (train+val only).

Reads the corpus built by `eval/phase3_corpus.py`. Every train+val table is added to
one `CandidateIndex` (the hidden-name copies are not). Then, for every PARENT_OF
pair, the child is queried (excluding itself) and the rank of its true parent is
recorded. The same is done with the child's hidden-name copy.

Reported (aggregates only, no names or values), to `results/phase3_candidate_recall.json`:
- recall@K for K = 1, 5, 10, 25, 50, the mean reciprocal rank and the share of
  queries where the parent got no score at all;
- the same by pair kind, by child/parent row ratio and by mutation label;
- the comparisons avoided: a brute-force search compares each query with all
  N - 1 other tables; candidate search hands only K to the next stage;
- index build time and query time;
- for false-friend pairs, how often the false friend's real counterpart ranks in
  the top K (column containment alone cannot reject them; Phase 4 must).
"""

from __future__ import annotations

import argparse
import time
from collections import defaultdict
from collections.abc import Collection, Sequence
from multiprocessing import get_all_start_methods, get_context
from typing import Any

import numpy as np

from benchmark.recipes import PairRecipe
from datasetdna.index.lsh import CandidateIndex
from datasetdna.index.store import SketchStore
from datasetdna.logging import configure_logging, get_logger
from datasetdna.results import write_result
from eval import phase3_corpus as pc

log = get_logger(__name__)
PROGRESS_EVERY = 200

RESULT_NAME = "phase3_candidate_recall"
KS = (1, 5, 10, 25, 50)
RATIO_EDGES = (0.01, 0.1, 0.5, 1.0)


def ratio_bucket(ratio: float) -> str:
    lo = 0.0
    for hi in RATIO_EDGES:
        if ratio < hi:
            return f"[{lo:g}, {hi:g})"
        lo = hi
    return f">= {RATIO_EDGES[-1]:g}"


def rank_of(suspects: Sequence[Any], target: str) -> int | None:
    """1-based rank of ``target`` among the suspects, or None if it got no score."""
    for i, s in enumerate(suspects, 1):
        if s.table_id == target:
            return i
    return None


def summarize(ranks: Sequence[int | None]) -> dict[str, Any]:
    n = len(ranks)
    if n == 0:
        return {"n": 0}
    found = [r for r in ranks if r is not None]
    out: dict[str, Any] = {"n": n}
    for k in KS:
        out[f"recall@{k}"] = round(sum(1 for r in found if r <= k) / n, 4)
    out["mrr"] = round(sum(1.0 / r for r in found) / n, 4)
    out["share_not_scored"] = round((n - len(found)) / n, 4)
    out["median_rank_when_scored"] = float(np.median(found)) if found else None
    return out


LINEAGE_KINDS = ("parent_child", "grandparent", "merge")


def run(workers: int = 1) -> dict[str, Any]:
    with SketchStore(pc.store_path()) as store:
        result = evaluate(store, pc.load_pairs(), set(pc.load_failed()), workers=workers)
    return {"corpus": pc.corpus_summary(), "splits": list(pc.SPLITS_USED), **result}


_STATE: dict[str, Any] = {}


def _answer(job: tuple[str, str, str]) -> tuple[int | None, int, float]:
    """(rank of the true parent, tables scored, query seconds) for one query."""
    _, query_id, target = job
    exclude = [query_id.removesuffix(pc.HIDDEN_SUFFIX)]
    t0 = time.perf_counter()
    suspects = _STATE["index"].query(
        _STATE["sketches"][query_id], _STATE["n_tables"], exclude=exclude
    )
    secs = time.perf_counter() - t0
    done = _STATE.setdefault("done", 0) + 1
    _STATE["done"] = done
    if done % PROGRESS_EVERY == 0:
        log.info("progress", extra={"queries_done_this_process": done})
    return rank_of(suspects, target), len(suspects), secs


def evaluate(
    store: SketchStore,
    pairs: Sequence[PairRecipe],
    failed: Collection[str],
    workers: int = 1,
) -> dict[str, Any]:
    """Rank every pair's true parent; aggregates only."""
    ids = [i for i in store.ids() if not i.endswith(pc.HIDDEN_SUFFIX)]
    hidden_ids = {i for i in store.ids() if i.endswith(pc.HIDDEN_SUFFIX)}
    rows = {i: int(store.meta(i)["n_rows"] or 0) for i in ids}
    start = time.perf_counter()
    index = CandidateIndex()
    for table_id in ids:
        index.add(table_id, store.get(table_id))
    build_seconds = time.perf_counter() - start
    n_tables = len(index)

    jobs: list[tuple[str, str, str]] = []  # (role, query id, true parent id)
    lineage: list[PairRecipe] = []
    missing: list[str] = []  # base ids of pairs whose sketches are not in the store
    for pair in pairs:
        if pair.pair_id in failed:
            continue
        a, b = pair.a.key(), pair.b.key()
        if a not in index or b not in index:
            missing.append(pair.a.base_id)
            continue
        if pair.kind == "false_friend":
            # b is the false friend; a is the real table it imitates.
            jobs.append(("false_friend", b, a))
        elif pair.edge == "PARENT_OF" and pair.kind in LINEAGE_KINDS:
            jobs.append(("lineage", b, a))
            lineage.append(pair)
            if b + pc.HIDDEN_SUFFIX in hidden_ids:
                jobs.append(("hidden", b + pc.HIDDEN_SUFFIX, a))

    _STATE.clear()
    _STATE.update(
        index=index,
        n_tables=n_tables,
        sketches={q: store.get(q) for _, q, _ in jobs},
    )
    if workers > 1 and "fork" not in get_all_start_methods():
        # Windows has no fork; sending the whole index to spawned workers would cost
        # more than it saves, so run the queries in this process instead.
        log.info("no_fork_running_sequentially", extra={"workers_asked": workers})
        workers = 1
    if workers <= 1:
        answers = [_answer(j) for j in jobs]
    else:
        # Fork after the index is built, so workers share it copy-on-write.
        with get_context("fork").Pool(workers) as pool:
            answers = pool.map(_answer, jobs, chunksize=4)
    _STATE.clear()

    ff_ranks = [
        ans[0] for (role, _, _), ans in zip(jobs, answers, strict=True) if role == "false_friend"
    ]
    hidden_rank = {
        q: ans[0] for (role, q, _), ans in zip(jobs, answers, strict=True) if role == "hidden"
    }
    lineage_answers = [
        ans for (role, _, _), ans in zip(jobs, answers, strict=True) if role == "lineage"
    ]
    query_secs = [ans[2] for ans in lineage_answers]
    touched = [ans[1] for ans in lineage_answers]
    records: list[dict[str, Any]] = []
    for pair, (rank, _, _) in zip(lineage, lineage_answers, strict=True):
        a, b = pair.a.key(), pair.b.key()
        hid = b + pc.HIDDEN_SUFFIX
        records.append(
            {
                "base": pair.a.base_id,
                "kind": pair.kind,
                "labels": sorted(pair.labels),
                "ratio": rows[b] / rows[a] if rows[a] else 0.0,
                "rank": rank,
                "rank_hidden": hidden_rank.get(hid),
                "has_hidden": hid in hidden_rank,
            }
        )

    by_kind: dict[str, list[int | None]] = defaultdict(list)
    by_ratio: dict[str, list[int | None]] = defaultdict(list)
    by_label: dict[str, list[int | None]] = defaultdict(list)
    for r in records:
        by_kind[r["kind"]].append(r["rank"])
        by_ratio[ratio_bucket(r["ratio"])].append(r["rank"])
        for label in r["labels"] or ["(none)"]:
            by_label[label].append(r["rank"])
    by_base: dict[str, list[int | None]] = defaultdict(list)
    for r in records:
        by_base[r["base"]].append(r["rank"])
    base_r10 = sorted(summarize(v)["recall@10"] for v in by_base.values())
    with_hidden = [r for r in records if r["has_hidden"]]
    return {
        "n_tables_indexed": n_tables,
        "n_queries": len(records),
        "pairs_skipped_no_sketch": {"n_pairs": len(missing), "n_bases": len(set(missing))},
        "overall": summarize([r["rank"] for r in records]),
        "recall@10_over_bases": {
            "n_bases": len(base_r10),
            "mean": round(float(np.mean(base_r10)), 4) if base_r10 else None,
            "min": base_r10[0] if base_r10 else None,
            "share_bases_below_0.5": round(float(np.mean([x < 0.5 for x in base_r10])), 4)
            if base_r10
            else None,
        },
        "hidden_names": {
            "named": summarize([r["rank"] for r in with_hidden]),
            "hidden": summarize([r["rank_hidden"] for r in with_hidden]),
        },
        "by_kind": {k: summarize(v) for k, v in sorted(by_kind.items())},
        "by_child_parent_row_ratio": {k: summarize(v) for k, v in sorted(by_ratio.items())},
        "by_label": {k: summarize(v) for k, v in sorted(by_label.items())},
        "comparisons_avoided": {
            f"K={k}": round(1 - k / max(1, n_tables - 1), 4) for k in KS if k < n_tables
        },
        "tables_scored_per_query": {
            "mean": round(float(np.mean(touched)), 1) if touched else None,
            "median": float(np.median(touched)) if touched else None,
            "share_of_corpus_mean": round(float(np.mean(touched)) / n_tables, 4)
            if touched
            else None,
        },
        "timing_seconds": {
            "index_build": round(build_seconds, 3),
            "query_median": round(float(np.median(query_secs)), 5) if query_secs else None,
            "query_p95": round(float(np.quantile(query_secs, 0.95)), 5) if query_secs else None,
        },
        "false_friend_real_table_rank": summarize(ff_ranks),
    }


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0] if __doc__ else None)
    parser.add_argument("--no-write", action="store_true")
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args(argv)
    configure_logging()
    result = run(args.workers)
    if args.no_write:
        import json

        print(json.dumps(result, indent=2, sort_keys=True))
    else:
        print(write_result(RESULT_NAME, result))


if __name__ == "__main__":
    main()
