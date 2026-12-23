"""Phase 5: the single frozen test run (D-049).

Scores the frozen test split once with the frozen Phase 4 bundle (D-048) and the
baselines, and writes `results/phase5_test.json` (aggregates only). Every score
comes with a 95% interval from the owner's base-level bootstrap (`eval/metrics.py`,
D-050): the 360 test pairs come from 24 bases.

Guards, checked before anything is scored:
- the test manifest must still have its frozen hash (`TEST_FROZEN.sha256`);
- the bundle's SHA-256 must be D-048's;
- `results/phase5_test.json` must not exist yet. With `--rerun-identical`, the run
  is repeated and must reproduce the committed numbers exactly (provenance aside);
  nothing is written.

What is scored:
- the frozen model: related vs unrelated (precision, recall, F1, AUC, ECE, Brier),
  edge type, the 8 labels on PARENT_OF pairs, direction with abstain (and the
  shuffle-only exact copies apart), false friends, and the D-038 aims;
- trivial baselines with cut-offs fitted on all of train+val, the "bigger table is
  the parent" rule, and SimClone trained on all of train+val.
A test pair whose tables could not be sketched has no features. It is counted, and
scored as the most cautious answer: unrelated, direction undecided, no labels.

Pair-level predictions go to gitignored `data/cache/experiments/phase5_test/` for
the error analysis (`eval/phase5_errors.py`).
"""

from __future__ import annotations

import argparse
import hashlib
import json
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.metrics import roc_auc_score

from benchmark.recipes import PairRecipe
from datasetdna.config import load_settings
from datasetdna.features.pair_features import FEATURE_NAMES
from datasetdna.logging import configure_logging, get_logger
from datasetdna.models import calibrate as cal
from datasetdna.models import train as tr
from datasetdna.models.relation import EDGE_TYPES, LABELS
from datasetdna.results import stamp, write_result
from eval import metrics as mt
from eval import phase3_corpus as pc
from eval import phase4_features as f4
from eval import phase4_validation as pv
from eval import phase5_simclone as ps
from eval import phase5_test_corpus as tc
from eval.baselines import simclone as sc
from eval.baselines import trivial as tb

log = get_logger(__name__)
RESULT_NAME = "phase5_test"
FROZEN_BUNDLE_SHA = "c8cf8b702927ad64123c90dfbdc614b9f917f193607d7665c2bec38fd71e5a02"  # D-048
N_BOOT = mt.N_BOOT


def bundle_path() -> Path:
    return load_settings().data_cache_dir / "models" / "phase4_bundle.pkl"


def result_path(results_dir: Path | None = None) -> Path:
    return (results_dir or load_settings().results_dir) / f"{RESULT_NAME}.json"


def predictions_path() -> Path:
    return tc.work_dir() / "predictions.json"


# --------------------------------------------------------------------------- guards


def check_bundle(path: Path, want: str = FROZEN_BUNDLE_SHA) -> None:
    got = hashlib.sha256(path.read_bytes()).hexdigest()
    if got != want:
        raise RuntimeError(f"bundle {got[:12]}… is not the frozen bundle {want[:12]}… (D-048)")


def check_not_run(path: Path, rerun_identical: bool) -> None:
    if path.exists() and not rerun_identical:
        raise RuntimeError(
            f"{path} exists: the test split is scored once (D-049); "
            "use --rerun-identical to check that it reproduces"
        )
    if rerun_identical and not path.exists():
        raise RuntimeError("--rerun-identical needs the committed result file")


# --------------------------------------------------------------------------- helpers


def _r(x: float | None) -> float | None:
    return None if x is None else round(float(x), 4)


def ci(
    metric: Callable[[np.ndarray], float | None], groups: Sequence[str], seed: int
) -> dict[str, Any]:
    b = mt.group_bootstrap(metric, groups, seed=seed, n_boot=N_BOOT)
    return {
        "value": _r(b.estimate),
        "ci95": [_r(b.low), _r(b.high)],
        "n_valid": b.n_valid,
    }


def _auc(y: np.ndarray, p: np.ndarray) -> float | None:
    return float(roc_auc_score(y, p)) if 0 < y.sum() < y.size else None


def related_block(
    y: np.ndarray,
    p: np.ndarray,
    groups: Sequence[str],
    seed: int,
    *,
    pred: np.ndarray | None = None,
    chances: bool = True,
) -> dict[str, Any]:
    """Scores with intervals. ``pred`` defaults to ``p >= 0.5``; ECE and Brier only
    when ``p`` holds chances (not a baseline's raw score)."""
    yes = p >= 0.5 if pred is None else pred
    s = mt.binary_scores(y, yes)
    out: dict[str, Any] = {
        "n": s.n,
        "positives": s.positives,
        "precision": ci(lambda i: mt.binary_scores(y[i], yes[i]).precision, groups, seed),
        "recall": ci(lambda i: mt.binary_scores(y[i], yes[i]).recall, groups, seed),
        "f1": ci(lambda i: mt.binary_scores(y[i], yes[i]).f1, groups, seed),
        "auc": ci(lambda i: _auc(y[i], p[i]), groups, seed),
    }
    if chances:
        out["ece"] = ci(lambda i: cal.expected_calibration_error(p[i], y[i]), groups, seed)
        out["brier"] = ci(lambda i: cal.brier_score(p[i], y[i]), groups, seed)
    return out


def direction_block(decisions: Sequence[str], groups: Sequence[str], seed: int) -> dict[str, Any]:
    dec = np.array(decisions, dtype=object)
    truth = ["A_IS_PARENT"] * len(dec)  # the benchmark lists the parent first
    d = mt.direction_scores(list(dec), truth)

    def acc(i: np.ndarray) -> float | None:
        return mt.direction_scores(list(dec[i]), ["A_IS_PARENT"] * len(i)).accuracy

    def abstain(i: np.ndarray) -> float | None:
        return mt.direction_scores(list(dec[i]), ["A_IS_PARENT"] * len(i)).abstain_rate

    return {
        "n": d.n,
        "decided": d.decided,
        "accuracy": ci(acc, groups, seed),
        "abstain_rate": ci(abstain, groups, seed),
    }


def _sub(seq: Sequence[str], mask: np.ndarray) -> list[str]:
    return [s for s, m in zip(seq, mask, strict=True) if m]


# --------------------------------------------------------------------------- run


def load_test_features(pairs: Sequence[PairRecipe]) -> tuple[np.ndarray, np.ndarray]:
    """Feature rows for the test pairs; rows of unsketched pairs are NaN, masked out."""
    rows = f4.read_cache(tc.features_dir())
    ok = np.array([p.pair_id in rows for p in pairs])
    x = np.full((len(pairs), len(FEATURE_NAMES)), np.nan)
    if ok.any():
        fs = f4.load_dataset([p for p, k in zip(pairs, ok, strict=True) if k], tc.features_dir())
        x[ok] = fs.x
    return x, ok


def run() -> tuple[dict[str, Any], dict[str, Any]]:
    seed = load_settings().seed
    test_hash = tc.check_frozen()
    check_bundle(bundle_path())
    bundle = tr.load(bundle_path())

    pairs = tc.load_test_pairs()
    groups = [p.a.base_id for p in pairs]
    edge = np.array([p.edge for p in pairs])
    y_rel = edge != "UNRELATED"
    par = edge == "PARENT_OF"
    x, ok = load_test_features(pairs)

    # The frozen model. Unsketched pairs: unrelated, undecided, no labels.
    p_rel = np.zeros(len(pairs))
    p_edge = np.tile(np.array([0.0, 0.0, 1.0]), (len(pairs), 1))
    p_lab = np.zeros((len(pairs), len(LABELS)))
    p_dir = np.full(len(pairs), 0.5)
    direction = ["UNDETERMINED"] * len(pairs)
    if ok.any():
        pred = tr.predict(bundle, x[ok])
        p_rel[ok], p_edge[ok], p_lab[ok], p_dir[ok] = (
            pred.p_related,
            pred.p_edge,
            pred.p_labels,
            pred.p_direction,
        )
        it = iter(pred.direction)
        direction = [next(it) if k else "UNDETERMINED" for k in ok]

    g_par = _sub(groups, par)
    dir_par = _sub(direction, par)
    shuffle = pv.shuffle_only_copies(pairs)
    model: dict[str, Any] = {"related": related_block(y_rel, p_rel, groups, seed)}

    truth = np.array([EDGE_TYPES.index(e) for e in edge])
    guess = p_edge.argmax(axis=1)
    model["edge_type"] = {
        "accuracy": ci(lambda i: float(np.mean(truth[i] == guess[i])), groups, seed),
        "order": list(EDGE_TYPES),
        "confusion_rows_truth_cols_predicted": [
            [int(((truth == t) & (guess == g)).sum()) for g in range(3)] for t in range(3)
        ],
    }
    y_lab = np.array([[lab in p.labels for lab in LABELS] for p in pairs])[par]
    pred_lab = (p_lab >= 0.5)[par]
    per = mt.per_label_scores(y_lab, pred_lab, LABELS)

    def label_f1(j: int) -> Callable[[np.ndarray], float | None]:
        return lambda i: mt.binary_scores(y_lab[i, j], pred_lab[i, j]).f1

    model["labels_on_parent_pairs"] = {
        name: {
            "positives": per[name].positives,
            "precision": _r(per[name].precision),
            "recall": _r(per[name].recall),
            "f1": ci(label_f1(j), g_par, seed),
            "auc": _r(_auc(y_lab[:, j], p_lab[par, j])),
        }
        for j, name in enumerate(LABELS)
    }
    model["labels_macro_f1"] = ci(
        lambda i: mt.macro_f1(mt.per_label_scores(y_lab[i], pred_lab[i], LABELS)), g_par, seed
    )
    shuf_par = shuffle[par]
    model["direction"] = {
        "threshold": bundle.threshold,
        "all_parent_pairs": direction_block(dir_par, g_par, seed),
        "shuffle_only_exact_copies": vars(
            mt.direction_scores(_sub(dir_par, shuf_par), ["A_IS_PARENT"] * int(shuf_par.sum()))
        ),
        "excluding_shuffle_only_copies": direction_block(
            _sub(dir_par, ~shuf_par), _sub(g_par, ~shuf_par), seed
        ),
        "confidence_calibration": pv.direction_confidence(p_dir[par]),
    }
    ff = np.array([p.kind == "false_friend" for p in pairs])
    model["false_friends"] = {
        "n": int(ff.sum()),
        "share_predicted_related": ci(
            lambda i: float(np.mean(p_rel[ff][i] >= 0.5)) if len(i) else None,
            _sub(groups, ff),
            seed,
        ),
    }

    # Baselines: fitted on all of train+val, applied once.
    tv_pairs = pc.load_pairs()
    tv = f4.load_dataset(tv_pairs, f4.cache_dir())
    y_tv = np.array([e != "UNRELATED" for e in tv.edge])
    base: dict[str, Any] = {}
    x_fill = np.where(ok[:, None], x, 0.0)

    for name, score_fn in tb.RELATED_BASELINES.items():
        cut = tb.best_cutoff(score_fn(tv.x), y_tv)
        score = np.where(ok, score_fn(x_fill), 0.0)
        yes = ok & (score >= cut)
        base[name] = related_block(y_rel, score, groups, seed, pred=yes, chances=False)
        base[name]["cutoff_from_trainval"] = _r(cut)
    share = float(y_rel.mean())
    base["always_related"] = {
        "precision": _r(share),
        "recall": 1.0,
        "f1": _r(2 * share / (1 + share)),
    }
    big = tb.bigger_is_parent(x_fill[par])
    big = [d if k else "UNDETERMINED" for d, k in zip(big, ok[par], strict=True)]
    base["direction_bigger_is_parent"] = direction_block(big, g_par, seed)

    # SimClone: features for the test pairs, then a forest trained on all of train+val.
    ps.build(tv_pairs, ps.cache_dir("trainval"))
    ps.build(pairs, ps.cache_dir("test"))
    xs_tv, ok_tv = ps.load_matrix(tv_pairs, ps.cache_dir("trainval"))
    xs, ok_s = ps.load_matrix(pairs, ps.cache_dir("test"))
    p_sim = np.zeros(len(pairs))
    if ok_s.any():
        p_sim[ok_s] = sc.fit_predict(xs_tv[ok_tv], y_tv[ok_tv], xs[ok_s], seed)
    base["simclone"] = related_block(y_rel, p_sim, groups, seed)
    base["simclone"]["n_failed_features"] = int((~ok_s).sum())
    base["simclone"]["false_friends_predicted_related"] = _r(float(np.mean(p_sim[ff] >= 0.5)))

    rel = model["related"]
    d_all = model["direction"]["all_parent_pairs"]

    def aim(value: float | None, target: float, higher: bool) -> dict[str, Any]:
        met = None if value is None else (value >= target if higher else value <= target)
        return {"value": value, "target": target, "met": met}

    targets = {
        "related_f1": aim(rel["f1"]["value"], pv.TARGETS["related_f1"], True),
        "related_auc": aim(rel["auc"]["value"], pv.TARGETS["related_auc"], True),
        "related_ece": aim(rel["ece"]["value"], pv.TARGETS["related_ece_max"], False),
        "direction_accuracy": aim(
            d_all["accuracy"]["value"], pv.TARGETS["direction_accuracy"], True
        ),
        "direction_abstain": aim(
            d_all["abstain_rate"]["value"], pv.TARGETS["direction_abstain_max"], False
        ),
        "false_friend_related": aim(
            model["false_friends"]["share_predicted_related"]["value"],
            pv.TARGETS["false_friend_related_max"],
            False,
        ),
    }
    result = {
        "split": "test",
        "test_manifest_sha256": test_hash,
        "bundle_sha256": FROZEN_BUNDLE_SHA,
        "n_pairs": len(pairs),
        "n_groups": len(set(groups)),
        "by_edge": {e: int((edge == e).sum()) for e in EDGE_TYPES},
        "n_unsketched_pairs": int((~ok).sum()),
        "bootstrap": {"method": "groups = base of table a, percentile", "n_boot": N_BOOT},
        "model": model,
        "targets_d038": targets,
        "baselines": base,
    }
    predictions = {
        p.pair_id: {
            "ok": bool(ok[i]),
            "p_related": float(p_rel[i]),
            "p_edge": [float(v) for v in p_edge[i]],
            "p_labels": [float(v) for v in p_lab[i]],
            "p_a_is_parent": float(p_dir[i]),
            "direction": direction[i],
            "p_simclone": float(p_sim[i]),
        }
        for i, p in enumerate(pairs)
    }
    return result, predictions


def _strip(body: dict[str, Any]) -> Any:
    return json.loads(json.dumps(body["result"], sort_keys=True))


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0] if __doc__ else None)
    parser.add_argument("--rerun-identical", action="store_true")
    args = parser.parse_args(argv)
    configure_logging()
    check_not_run(result_path(), args.rerun_identical)
    provenance = stamp()
    result, predictions = run()
    if args.rerun_identical:
        committed = json.loads(result_path().read_text(encoding="utf-8"))
        if _strip(committed) != json.loads(json.dumps(result, sort_keys=True)):
            raise SystemExit("the rerun does not reproduce results/phase5_test.json")
        print("reproduced: results/phase5_test.json")
        return
    predictions_path().write_text(json.dumps(predictions, sort_keys=True), encoding="utf-8")
    print(write_result(RESULT_NAME, result, provenance=provenance))


if __name__ == "__main__":
    main()
