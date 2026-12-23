"""Phase 4 validation: grouped cross-validation of the owner's models on train+val.

Uses the features cached by `eval/phase4_features.py` and the owner's
`models/train.py` (`train_final`, D-044): seeded 5-fold GroupKFold by base dataset,
cross-fitted calibration, the direction threshold, and the final bundle. The test
split is never read.

Writes `results/phase4_validation.json` (aggregates only, no names or values):
- related vs unrelated: precision, recall, F1 at 0.5, ROC AUC, ECE (10 bins) and
  Brier score, raw and calibrated, pooled over folds and as mean and spread over
  folds, plus reliability-plot data;
- edge type: accuracy and the 3 x 3 confusion counts;
- each label (PARENT_OF pairs): positives, precision, recall, F1, AUC. A fold with
  no positives has no recall; it is skipped in the fold mean, never counted as 0
  (loop 9 note);
- direction (PARENT_OF pairs): the chosen threshold, accuracy on decided pairs and
  abstain rate, also for shuffle-only exact copies, which are undecidable by design
  (loop 10 note), and how well direction confidence matches being right. The
  threshold is picked on the same out-of-fold chances, so this accuracy is slightly
  optimistic (D-044);
- false friends predicted related;
- the D-038 targets, met or not;
- trivial baselines on the same folds, plus "always related" for scale: most pairs
  are related, so F1 alone flatters every method;
- feature-group ablations: the group's columns set to missing, full CV rerun.

The summary is also logged to offline W&B (`eval/tracking.py`), unless `--no-wandb`.

The final bundle is saved under the gitignored `data/cache/models/`; its SHA-256 is
recorded so the frozen model can be matched to this result.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from collections.abc import Sequence
from typing import Any

import numpy as np
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support, roc_auc_score

from benchmark.recipes import PairRecipe
from datasetdna.config import load_settings
from datasetdna.features.pair_features import FEATURE_GROUPS, FEATURE_NAMES, GROUPS
from datasetdna.logging import configure_logging, get_logger
from datasetdna.models import calibrate as cal
from datasetdna.models import train as tr
from datasetdna.models.direction import decide
from datasetdna.models.relation import EDGE_TYPES, LABELS
from datasetdna.results import stamp, write_result
from eval import metrics as mt
from eval import phase3_corpus as pc
from eval import phase4_features as f4
from eval.baselines import trivial as tb

log = get_logger(__name__)
RESULT_NAME = "phase4_validation"

# D-038 (owner approved 2026-12-22).
TARGETS = {
    "related_f1": 0.85,
    "related_auc": 0.90,
    "direction_accuracy": 0.80,
    "direction_abstain_max": 0.20,
    "related_ece_max": 0.05,
    "false_friend_related_max": 0.20,
}


def _r(x: float | None) -> float | None:
    return None if x is None or not np.isfinite(x) else round(float(x), 4)


def binary_metrics(y: np.ndarray, p: np.ndarray, cut: float = 0.5) -> dict[str, Any]:
    """Precision, recall, F1 at ``cut``; AUC, ECE, Brier. Undefined values are None."""
    y = y.astype(bool)
    s = mt.binary_scores(y, p >= cut)  # the owner's eval/metrics.py (loop 13)
    out: dict[str, Any] = {"n": s.n, "positives": s.positives}
    out |= {"precision": _r(s.precision), "recall": _r(s.recall), "f1": _r(s.f1)}
    out["auc"] = _r(roc_auc_score(y, p)) if 0 < y.sum() < y.size else None
    out["ece"] = _r(cal.expected_calibration_error(p, y)) if y.size else None
    out["brier"] = _r(cal.brier_score(p, y)) if y.size else None
    return out


def fold_spread(
    y: np.ndarray, p: np.ndarray, fold: np.ndarray, keys: Sequence[str]
) -> dict[str, Any]:
    """Mean and standard deviation over folds, skipping folds where a value is undefined."""
    per = [binary_metrics(y[fold == k], p[fold == k]) for k in np.unique(fold)]
    out: dict[str, Any] = {}
    for key in keys:
        f = mt.fold_summary([m[key] for m in per])
        out[key] = {"mean": _r(f.mean), "std": _r(f.std), "n_folds": f.n_folds}
    return out


def direction_metrics(decisions: Sequence[str]) -> dict[str, Any]:
    return tb.direction_summary(decisions)


def direction_confidence(p_a: np.ndarray) -> dict[str, Any]:
    """Calibration of direction confidence, ``max(p, 1 - p)``, against being right.

    In the benchmark table ``a`` is always the parent, so a pair is right when
    ``p > 0.5``. Pairs at exactly 0.5 (no direction at all) are left out.
    """
    keep = p_a != 0.5
    if not keep.any():
        return {"n": 0, "ece": None, "brier": None, "reliability": []}
    conf = np.maximum(p_a[keep], 1 - p_a[keep])
    right = p_a[keep] > 0.5
    return {
        "n": int(keep.sum()),
        "mean_confidence": _r(float(conf.mean())),
        "share_right": _r(float(right.mean())),
        "ece": _r(cal.expected_calibration_error(conf, right)),
        "brier": _r(cal.brier_score(conf, right)),
        "reliability": reliability(conf, right),
    }


def reliability(p: np.ndarray, y: np.ndarray) -> list[dict[str, Any]]:
    return [
        {
            "lo": round(b.lo, 2),
            "hi": round(b.hi, 2),
            "count": b.count,
            "mean_p": _r(b.mean_p),
            "frac_pos": _r(b.frac_pos),
        }
        for b in cal.reliability_bins(p, y)
    ]


def shuffle_only_copies(pairs: Sequence[PairRecipe]) -> np.ndarray:
    """EXACT_COPY pairs made by `shuffle` alone: content-identical, undecidable."""
    return np.array(
        [
            "EXACT_COPY" in p.labels
            and [s.name for s in p.b.steps[len(p.a.steps) :]] == ["shuffle"]
            for p in pairs
        ]
    )


def evaluate_oof(
    oof: tr.OOFPredictions,
    fs: f4.FeatureSet,
    threshold: float,
    shuffle_only: np.ndarray,
) -> dict[str, Any]:
    edge = np.array(fs.edge)
    par = edge == "PARENT_OF"
    y_rel = edge != "UNRELATED"
    out: dict[str, Any] = {
        "related": {
            "calibrated": binary_metrics(y_rel, oof.cal_related),
            "raw": binary_metrics(y_rel, oof.p_related),
            "over_folds": fold_spread(
                y_rel, oof.cal_related, oof.fold, ["f1", "auc", "ece", "brier"]
            ),
            "reliability_calibrated": reliability(oof.cal_related, y_rel),
            "reliability_raw": reliability(oof.p_related, y_rel),
        }
    }
    truth = np.array([EDGE_TYPES.index(e) for e in fs.edge])
    guess = oof.p_edge.argmax(axis=1)
    out["edge_type"] = {
        "accuracy": _r(float(np.mean(truth == guess))),
        "order": list(EDGE_TYPES),
        "confusion_rows_truth_cols_predicted": confusion_matrix(
            truth, guess, labels=[0, 1, 2]
        ).tolist(),
    }
    labels_out: dict[str, Any] = {}
    for j, name in enumerate(LABELS):
        y = np.array([name in lab for lab in fs.labels])[par]
        p = oof.cal_labels[par, j]
        labels_out[name] = {
            **binary_metrics(y, p),
            "over_folds": fold_spread(y, p, oof.fold[par], ["recall", "f1"]),
        }
    out["labels_on_parent_pairs"] = labels_out
    dec = decide(oof.cal_direction[par], threshold)
    fold_par = oof.fold[par]
    per_fold = [
        direction_metrics([d for d, f in zip(dec, fold_par, strict=True) if f == k])
        for k in np.unique(fold_par)
    ]
    acc = [m["accuracy_on_decided"] for m in per_fold if m["accuracy_on_decided"] is not None]
    abst = [m["abstain_rate"] for m in per_fold if m["abstain_rate"] is not None]
    shuf = shuffle_only[par]
    out["direction"] = {
        "threshold": threshold,
        "threshold_note": "picked on the same out-of-fold chances; accuracy slightly optimistic",
        "all_parent_pairs": direction_metrics(dec),
        "over_folds": {
            "accuracy_mean": _r(float(np.mean(acc))) if acc else None,
            "accuracy_std": _r(float(np.std(acc))) if acc else None,
            "abstain_mean": _r(float(np.mean(abst))) if abst else None,
            "abstain_std": _r(float(np.std(abst))) if abst else None,
        },
        "shuffle_only_exact_copies": direction_metrics(
            [d for d, s in zip(dec, shuf, strict=True) if s]
        ),
        "excluding_shuffle_only_copies": direction_metrics(
            [d for d, s in zip(dec, shuf, strict=True) if not s]
        ),
        "confidence_calibration": direction_confidence(oof.cal_direction[par]),
    }
    ff = np.array([k == "false_friend" for k in fs.kind])
    out["false_friends"] = {
        "n": int(ff.sum()),
        "share_predicted_related": _r(float(np.mean(oof.cal_related[ff] >= 0.5)))
        if ff.any()
        else None,
    }
    return out


def targets(m: dict[str, Any]) -> dict[str, Any]:
    rel = m["related"]["calibrated"]
    d = m["direction"]["all_parent_pairs"]
    ff = m["false_friends"]["share_predicted_related"]

    def row(value: float | None, target: float, higher: bool) -> dict[str, Any]:
        met = None if value is None else (value >= target if higher else value <= target)
        return {"value": value, "target": target, "met": met}

    return {
        "related_f1": row(rel["f1"], TARGETS["related_f1"], True),
        "related_auc": row(rel["auc"], TARGETS["related_auc"], True),
        "related_ece": row(rel["ece"], TARGETS["related_ece_max"], False),
        "direction_accuracy": row(d["accuracy_on_decided"], TARGETS["direction_accuracy"], True),
        "direction_abstain": row(d["abstain_rate"], TARGETS["direction_abstain_max"], False),
        "false_friend_related": row(ff, TARGETS["false_friend_related_max"], False),
    }


def baselines(fs: f4.FeatureSet, fold: np.ndarray) -> dict[str, Any]:
    edge = np.array(fs.edge)
    y = edge != "UNRELATED"
    out: dict[str, Any] = {}
    for name, score_fn in tb.RELATED_BASELINES.items():
        s = score_fn(fs.x)
        pred = tb.related_oof(s, y, fold)
        prec, rec, f1, _ = precision_recall_fscore_support(
            y, pred, average="binary", zero_division=0
        )
        out[name] = {
            "precision": _r(prec),
            "recall": _r(rec),
            "f1": _r(f1),
            "auc": _r(roc_auc_score(y, s)),
        }
    share = float(y.mean())
    out["always_related"] = {
        "precision": _r(share),
        "recall": 1.0,
        "f1": _r(2 * share / (1 + share)),
        "auc": 0.5,
    }
    par = edge == "PARENT_OF"
    out["direction_bigger_is_parent"] = tb.direction_summary(tb.bigger_is_parent(fs.x[par]))
    return out


def ablations(fs: f4.FeatureSet, seed: int) -> dict[str, Any]:
    edge = np.array(fs.edge)
    y = edge != "UNRELATED"
    par = edge == "PARENT_OF"
    out: dict[str, Any] = {}
    for g in GROUPS:
        cols = np.array([FEATURE_GROUPS[n] == g for n in FEATURE_NAMES])
        x = fs.x.copy()
        x[:, cols] = np.nan
        log.info("ablation", extra={"group": g})
        oof = tr.cross_validate(x, fs.edge, fs.labels, fs.groups, seed=seed)
        t = tr.choose_threshold(oof.cal_direction[par])
        rel = binary_metrics(y, oof.cal_related)
        out[f"without_{g}"] = {
            "n_columns_removed": int(cols.sum()),
            "related_f1": rel["f1"],
            "related_auc": rel["auc"],
            "direction": direction_metrics(decide(oof.cal_direction[par], t)),
            "direction_threshold": t,
        }
    return out


def run(*, with_ablations: bool = True) -> dict[str, Any]:
    seed = load_settings().seed
    pairs = pc.load_pairs()
    fs = f4.load_dataset(pairs, f4.cache_dir())
    sha = stamp()["git_sha"] or "unknown"
    log.info("training", extra={"n_pairs": len(pairs)})
    bundle, oof = tr.train_final(fs.x, fs.edge, fs.labels, fs.groups, code_sha=sha, seed=seed)
    metrics = evaluate_oof(oof, fs, bundle.threshold, shuffle_only_copies(pairs))
    model_dir = load_settings().data_cache_dir / "models"
    model_dir.mkdir(parents=True, exist_ok=True)
    path = model_dir / "phase4_bundle.pkl"
    if path.exists():
        # The bundle is frozen (D-048): a rerun never replaces it. The retrained model
        # must predict exactly what the frozen one predicts. (The files can differ in
        # bytes: the bundle records the git commit it was trained at.)
        frozen = tr.load(path)
        a, b = tr.predict(frozen, fs.x), tr.predict(bundle, fs.x)
        same = frozen.threshold == bundle.threshold and all(
            np.array_equal(getattr(a, k), getattr(b, k))
            for k in ("p_related", "p_edge", "p_labels", "p_direction")
        )
        if not same:
            raise RuntimeError("the retrained model differs from the frozen bundle (D-048)")
    else:
        tr.save(bundle, path)
    result: dict[str, Any] = {
        "splits": list(pc.SPLITS_USED),
        "n_pairs": len(pairs),
        "n_groups": len(set(fs.groups)),
        "by_edge": {e: fs.edge.count(e) for e in EDGE_TYPES},
        "n_features": len(FEATURE_NAMES),
        "feature_names_hash": f4.names_hash(),
        "cv": {"method": "GroupKFold by base dataset, shuffled", "n_folds": tr.N_FOLDS},
        "ece_bins": cal.N_BINS,
        **metrics,
        "targets_d038": targets(metrics),
        "baselines": baselines(fs, oof.fold),
        "bundle": {
            "file": "data/cache/models/phase4_bundle.pkl (gitignored)",
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "threshold": bundle.threshold,
            "label_calibrators_fitted": [c is not None for c in bundle.cal_labels],
        },
    }
    if with_ablations:
        result["ablations"] = ablations(fs, seed)
    return result


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0] if __doc__ else None)
    parser.add_argument("--no-write", action="store_true")
    parser.add_argument("--no-ablations", action="store_true")
    parser.add_argument("--no-wandb", action="store_true", help="skip the offline W&B log")
    args = parser.parse_args(argv)
    configure_logging()
    provenance = stamp()
    result = run(with_ablations=not args.no_ablations)
    if args.no_write:
        print(json.dumps(result, indent=2, sort_keys=True))
    else:
        print(write_result(RESULT_NAME, result, provenance=provenance))
    if not args.no_wandb:
        from eval.tracking import log_run

        summary = {k: result[k] for k in ("related", "direction", "targets_d038", "baselines")}
        summary["related"] = {k: v for k, v in summary["related"].items() if "reliability" not in k}
        config = {"seed": provenance["seed"], "git_sha": provenance["git_sha"], **result["cv"]}
        log_run(RESULT_NAME, config, summary)


if __name__ == "__main__":
    main()
