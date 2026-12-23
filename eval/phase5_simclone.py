"""Phase 5: the SimClone baseline's features and its grouped cross-validation.

Computes the 14 SimClone features (`eval/baselines/simclone.py`) for every pair of a
split, from the cached, license-checked base tables, into a resumable cache under
gitignored `data/cache/experiments/simclone/<split>/`. Then, for train+val, scores
the related-vs-unrelated question with the same grouped folds as the owner's
`models/train.py` (seeded `GroupKFold` over the base of table a, D-045), and writes
`results/phase5_simclone_cv.json`.

The test split's features are computed by the test run (`eval/phase5_test_run.py`),
never here.
"""

from __future__ import annotations

import argparse
import json
import time
from collections.abc import Sequence
from multiprocessing import get_context
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold

from benchmark.base_tables import load_registry
from benchmark.build_benchmark import CachedLoader
from benchmark.recipes import PairRecipe
from datasetdna.config import load_settings
from datasetdna.logging import configure_logging, get_logger
from datasetdna.models import calibrate as cal
from datasetdna.models import train as tr
from datasetdna.results import stamp, write_result
from eval import metrics as mt
from eval import phase3_corpus as pc
from eval.baselines import simclone as sc

log = get_logger(__name__)
RESULT_NAME = "phase5_simclone_cv"
PROGRESS_EVERY = 100

_STATE: dict[str, Any] = {}


def cache_dir(split_name: str) -> Path:
    return pc.corpus_dir().parent / "simclone" / split_name


def _init_worker() -> None:
    configure_logging()
    registry = {t.id: t for t in load_registry().tables}
    _STATE["load"] = CachedLoader(registry, load_settings().data_cache_dir, keep=3)


def _job(pair: PairRecipe) -> tuple[str, list[float] | None, float]:
    start = time.perf_counter()
    try:
        a, _ = pc.materialize_with_lineage(pair.a, _STATE["load"])
        b, _ = pc.materialize_with_lineage(pair.b, _STATE["load"])
        row: list[float] | None = list(sc.pair_features(a, b).values())
    except Exception as exc:  # recorded, never silently dropped
        log.warning("simclone_failed", extra={"pair": pair.pair_id, "err": repr(exc)})
        row = None
    return pair.pair_id, row, time.perf_counter() - start


def read_cache(directory: Path) -> dict[str, dict[str, Any]]:
    path = directory / "rows.jsonl"
    rows: dict[str, dict[str, Any]] = {}
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                rec = json.loads(line)
                rows[rec["pair_id"]] = rec
    meta = directory / "meta.json"
    if rows and json.loads(meta.read_text(encoding="utf-8"))["names"] != list(sc.FEATURE_NAMES):
        raise RuntimeError(f"{directory} holds another SimClone feature list; delete it")
    return rows


def build(pairs: Sequence[PairRecipe], directory: Path, *, workers: int = 1) -> int:
    """Compute and append features for pairs not yet cached. Returns how many were added."""
    directory.mkdir(parents=True, exist_ok=True)
    done = read_cache(directory)
    (directory / "meta.json").write_text(
        json.dumps({"names": list(sc.FEATURE_NAMES)}), encoding="utf-8"
    )
    todo = [p for p in pairs if p.pair_id not in done]
    log.info("simclone_build", extra={"cached": len(done), "todo": len(todo)})
    added = 0
    with (directory / "rows.jsonl").open("a", encoding="utf-8") as out:

        def keep(pair_id: str, row: list[float] | None, secs: float) -> None:
            out.write(json.dumps({"pair_id": pair_id, "row": row, "secs": round(secs, 4)}) + "\n")
            out.flush()

        if workers <= 1:
            _init_worker()
            for p in todo:
                keep(*_job(p))
                added += 1
        else:
            with get_context("spawn").Pool(workers, initializer=_init_worker) as pool:
                for res in pool.imap_unordered(_job, todo, chunksize=4):
                    keep(*res)
                    added += 1
                    if added % PROGRESS_EVERY == 0:
                        log.info("progress", extra={"added": added, "of": len(todo)})
    return added


def load_matrix(pairs: Sequence[PairRecipe], directory: Path) -> tuple[np.ndarray, np.ndarray]:
    """Feature rows in pair order, and a mask of pairs whose features failed."""
    rows = read_cache(directory)
    missing = [p.pair_id for p in pairs if p.pair_id not in rows]
    if missing:
        raise RuntimeError(f"{len(missing)} pairs have no SimClone row; run the build first")
    ok = np.array([rows[p.pair_id]["row"] is not None for p in pairs])
    x = np.zeros((len(pairs), len(sc.FEATURE_NAMES)))
    for i, p in enumerate(pairs):
        if ok[i]:
            x[i] = rows[p.pair_id]["row"]
    return x, ok


def folds(groups: Sequence[str], seed: int, n_folds: int = tr.N_FOLDS) -> np.ndarray:
    """The same fold assignment as `models/train.cross_validate` for these groups."""
    fold = np.full(len(groups), -1, dtype=np.intp)
    splitter = GroupKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    for k, (_, test_idx) in enumerate(splitter.split(np.zeros((len(groups), 1)), groups=groups)):
        fold[test_idx] = k
    return fold


def cross_validate(
    x: np.ndarray, y: np.ndarray, ok: np.ndarray, fold: np.ndarray, seed: int
) -> np.ndarray:
    """Out-of-fold chances. A pair whose features failed gets 0 (predicted unrelated)."""
    p = np.zeros(len(y))
    for k in np.unique(fold):
        test = fold == k
        train = ~test & ok
        p[test & ok] = sc.fit_predict(x[train], y[train], x[test & ok], seed)
    return p


def evaluate(
    y: np.ndarray, p: np.ndarray, fold: np.ndarray, groups: Sequence[str]
) -> dict[str, Any]:
    pred = p >= 0.5
    s = mt.binary_scores(y, pred)
    per_fold = [mt.binary_scores(y[fold == k], pred[fold == k]).f1 for k in np.unique(fold)]
    return {
        "precision": s.precision,
        "recall": s.recall,
        "f1": s.f1,
        "auc": float(roc_auc_score(y, p)),
        "ece": cal.expected_calibration_error(p, y),
        "brier": cal.brier_score(p, y),
        "f1_over_folds": vars(mt.fold_summary(per_fold)),
        "n": s.n,
        "positives": s.positives,
        "n_groups": len(set(groups)),
    }


def _round(d: Any) -> Any:
    if isinstance(d, dict):
        return {k: _round(v) for k, v in d.items()}
    if isinstance(d, float):
        return round(d, 4)
    return d


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0] if __doc__ else None)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--no-write", action="store_true")
    args = parser.parse_args(argv)
    configure_logging()
    provenance = stamp()
    seed = load_settings().seed
    pairs = pc.load_pairs()  # train+val only
    directory = cache_dir("trainval")
    build(pairs, directory, workers=args.workers)
    x, ok = load_matrix(pairs, directory)
    y = np.array([p.edge != "UNRELATED" for p in pairs])
    groups = [p.a.base_id for p in pairs]
    fold = folds(groups, seed)
    p = cross_validate(x, y, ok, fold, seed)
    secs = sorted(r["secs"] for r in read_cache(directory).values())
    false_friend = np.array([p_.kind == "false_friend" for p_ in pairs])
    result = {
        "splits": list(pc.SPLITS_USED),
        "method": "SimClone reimplementation, D-051 deviations",
        "features": list(sc.FEATURE_NAMES),
        "caps": {"rows": sc.MAX_ROWS, "cols": sc.MAX_COLS, "chars": sc.MAX_CHARS, "k": sc.TOP_K},
        "classifier": {"model": "RandomForestClassifier", "n_estimators": sc.N_TREES},
        "n_failed_features": int((~ok).sum()),
        "related": evaluate(y, p, fold, groups),
        "false_friends_predicted_related": float(np.mean(p[false_friend] >= 0.5)),
        "seconds_per_pair": {"median": secs[len(secs) // 2], "max": secs[-1]},
    }
    result = _round(result)
    if args.no_write:
        print(json.dumps(result, indent=2, sort_keys=True))
    else:
        print(write_result(RESULT_NAME, result, provenance=provenance))


if __name__ == "__main__":
    main()
