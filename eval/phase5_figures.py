"""Phase 5 figures, drawn only from committed result files.

Reads `results/phase4_validation.json` (cross-validation on train+val),
`results/phase5_test.json` (the single test run) and
`results/phase5_error_analysis.json`, and writes PNGs to `results/figures/`. No data,
cache or model is needed, so the figures reproduce from a fresh clone.

Style: static images on a white surface. Two series at most per chart, in the first
two slots of the validated default palette (blue, orange), always with a legend.
Sequential values use one blue ramp. One axis per panel; text in text greys. The font
is DejaVu Sans, which ships with matplotlib, so the PNGs are the same on every OS.
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes
from matplotlib.figure import Figure

from datasetdna.config import load_settings

CV = "#257de0"  # slot 1, blue: cross-validation (train+val)
TEST = "#f47230"  # slot 2, orange: the test split
TEXT = "#191919"
MUTED = "#666666"
GRID = "#e6e6e6"
DPI = 200

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",  # ships with matplotlib: same bytes on every OS
        "font.size": 9,
        "axes.edgecolor": MUTED,
        "axes.labelcolor": TEXT,
        "axes.titlecolor": TEXT,
        "axes.titlesize": 10,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.color": GRID,
        "grid.linewidth": 0.6,
        "legend.frameon": False,
        "svg.hashsalt": "datasetdna",
        "path.simplify": False,
    }
)


def load(results_dir: Path) -> dict[str, dict[str, Any]]:
    names = ("phase4_validation", "phase5_test", "phase5_error_analysis")
    return {
        n: json.loads((results_dir / f"{n}.json").read_text(encoding="utf-8"))["result"]
        for n in names
    }


def _save(fig: Figure, out: Path) -> Path:
    fig.set_layout_engine("constrained")
    fig.savefig(out, dpi=DPI, bbox_inches="tight", metadata={"Software": None})
    plt.close(fig)
    return out


def _reliability(ax: Axes, bins: Sequence[dict[str, Any]], color: str, label: str) -> None:
    pts = [(b["mean_p"], b["frac_pos"], b["count"]) for b in bins if b["count"]]
    x, y, _ = zip(*pts, strict=True)
    ax.plot(x, y, color=color, lw=2, marker="o", ms=5, label=label, zorder=3)


def _diag(ax: Axes, xlabel: str, ylabel: str) -> None:
    ax.plot([0, 1], [0, 1], color=MUTED, lw=1, ls="--", zorder=1, label="perfect calibration")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.02)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_aspect("equal")


def fig_reliability(r: dict[str, dict[str, Any]], out_dir: Path) -> Path:
    cv, test = r["phase4_validation"], r["phase5_test"]
    errs = r["phase5_error_analysis"]
    fig, axes = plt.subplots(1, 2, figsize=(8.4, 4.0))
    ax = axes[0]
    _diag(ax, "predicted chance of related", "share actually related")
    _reliability(
        ax,
        cv["related"]["reliability_calibrated"],
        CV,
        f"cross-validation (ECE {cv['related']['calibrated']['ece']})",
    )
    _reliability(
        ax,
        errs["reliability_related_test"],
        TEST,
        f"test (ECE {test['model']['related']['ece']['value']})",
    )
    ax.set_title("Related or not")
    ax.legend(loc="upper left")
    ax = axes[1]
    _diag(ax, "confidence in the chosen direction", "share where it was right")
    cvd = cv["direction"]["confidence_calibration"]
    td = test["model"]["direction"]["confidence_calibration"]
    _reliability(ax, cvd["reliability"], CV, f"cross-validation (ECE {cvd['ece']})")
    _reliability(ax, td["reliability"], TEST, f"test (ECE {td['ece']})")
    ax.set_xlim(0.5, 1)
    ax.set_ylim(0.5, 1.02)
    ax.set_title("Direction (parent pairs)")
    ax.legend(loc="upper left")
    fig.suptitle(
        "Calibration: dots near the dashed line mean the chances can be taken at face value"
        "\n(10 bins; the middle bins hold few pairs, so they jump)",
        color=TEXT,
        fontsize=10,
    )
    return _save(fig, out_dir / "reliability.png")


def fig_confusion(r: dict[str, dict[str, Any]], out_dir: Path) -> Path:
    cv, test = r["phase4_validation"]["edge_type"], r["phase5_test"]["model"]["edge_type"]
    order = [o.replace("_", " ").title().replace(" Of", " of") for o in cv["order"]]
    fig, axes = plt.subplots(1, 2, figsize=(8.4, 3.6))
    for ax, block, title in ((axes[0], cv, "Cross-validation"), (axes[1], test, "Test")):
        m = np.array(block["confusion_rows_truth_cols_predicted"], dtype=float)
        share = m / m.sum(axis=1, keepdims=True)
        ax.imshow(share, cmap="Blues", vmin=0, vmax=1)
        ax.grid(False)
        for i in range(3):
            for j in range(3):
                ax.text(
                    j,
                    i,
                    f"{int(m[i, j])}\n{share[i, j]:.0%}",
                    ha="center",
                    va="center",
                    fontsize=8,
                    color="white" if share[i, j] > 0.6 else TEXT,
                )
        ax.set_xticks(range(3), order)
        ax.set_yticks(range(3), order)
        ax.set_xlabel("predicted")
        if ax is axes[0]:
            ax.set_ylabel("true")
        acc = (
            block["accuracy"]["value"] if isinstance(block["accuracy"], dict) else block["accuracy"]
        )
        ax.set_title(f"{title} (accuracy {acc})")
        for s in ax.spines.values():
            s.set_visible(False)
    fig.suptitle(
        "Edge type: count and share of each true row. Siblings are often called parent-child",
        color=TEXT,
        fontsize=10,
    )
    return _save(fig, out_dir / "edge_confusion.png")


def fig_labels(r: dict[str, dict[str, Any]], out_dir: Path) -> Path:
    cv = r["phase4_validation"]["labels_on_parent_pairs"]
    test = r["phase5_test"]["model"]["labels_on_parent_pairs"]
    names = sorted(cv, key=lambda n: test[n]["f1"]["value"])
    y = np.arange(len(names))
    h = 0.36
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    ax.barh(y + h / 2 + 0.01, [cv[n]["f1"] for n in names], h, color=CV, label="cross-validation")
    tv = np.array([test[n]["f1"]["value"] for n in names])
    lo = np.array([test[n]["f1"]["ci95"][0] for n in names])
    hi = np.array([test[n]["f1"]["ci95"][1] for n in names])
    ax.barh(y - h / 2 - 0.01, tv, h, color=TEST, label="test (95% range)")
    ax.errorbar(
        tv,
        y - h / 2 - 0.01,
        xerr=[tv - lo, hi - tv],
        fmt="none",
        ecolor=TEXT,
        elinewidth=1,
        capsize=2,
    )
    for i, n in enumerate(names):
        if tv[i] == 0:
            ax.text(0.01, i - h / 2 - 0.01, "0.0 on test", va="center", fontsize=7, color=TEXT)
        ax.text(
            1.02, i, f"{test[n]['positives']} test positives", va="center", fontsize=7, color=MUTED
        )
    ax.set_yticks(y, [n.replace("_", " ").lower() for n in names])
    ax.set_xlim(0, 1.0)
    ax.set_xlabel("F1 on parent pairs")
    ax.grid(axis="y", visible=False)
    ax.legend(loc="lower right")
    ax.set_title("Change labels: subsets are found, a changed target is not")
    return _save(fig, out_dir / "label_f1.png")


def fig_baselines(r: dict[str, dict[str, Any]], out_dir: Path) -> Path:
    test = r["phase5_test"]
    rows = [("DatasetDNA (frozen model)", test["model"]["related"]["auc"])]
    names = {
        "simclone": "SimClone (reimplemented)",
        "value_overlap": "value overlap",
        "column_name_match": "column names",
        "shape_match": "shape",
    }
    rows += [(label, test["baselines"][k]["auc"]) for k, label in names.items()]
    rows.sort(key=lambda t: t[1]["value"])
    y = np.arange(len(rows))
    v = np.array([b["value"] for _, b in rows])
    lo = np.array([b["ci95"][0] for _, b in rows])
    hi = np.array([b["ci95"][1] for _, b in rows])
    fig, ax = plt.subplots(figsize=(6.4, 2.8))
    ax.barh(y, v, 0.55, color=TEST)
    ax.errorbar(v, y, xerr=[v - lo, hi - v], fmt="none", ecolor=TEXT, elinewidth=1, capsize=2)
    for i, val in enumerate(v):
        ax.text(min(hi[i], 1.0) + 0.01, i, f"{val:.3f}", va="center", fontsize=8, color=TEXT)
    ax.axvline(0.5, color=MUTED, lw=1, ls="--")
    ax.text(0.505, -0.75, "chance", color=MUTED, fontsize=7)
    ax.set_yticks(y, [n for n, _ in rows])
    ax.set_xlim(0.5, 1.06)
    ax.set_xlabel("AUC, related vs unrelated, test split (95% range over bases)")
    ax.grid(axis="y", visible=False)
    ax.set_title("Test split: the model against the baselines")
    return _save(fig, out_dir / "baselines_auc.png")


def fig_ablations(r: dict[str, dict[str, Any]], out_dir: Path) -> Path:
    cv = r["phase4_validation"]
    full_auc = cv["related"]["calibrated"]["auc"]
    full_dir = cv["direction"]["all_parent_pairs"]["accuracy_on_decided"]
    groups = sorted(cv["ablations"])
    labels = [g.replace("without_", "") for g in groups]
    d_auc = [cv["ablations"][g]["related_auc"] - full_auc for g in groups]
    d_dir = [cv["ablations"][g]["direction"]["accuracy_on_decided"] - full_dir for g in groups]
    fig, axes = plt.subplots(1, 2, figsize=(8.4, 2.8), sharey=True)
    for ax, d, title in (
        (axes[0], d_auc, f"related AUC (full model {full_auc})"),
        (axes[1], d_dir, f"direction accuracy (full model {full_dir})"),
    ):
        y = np.arange(len(labels))
        ax.barh(y, d, 0.55, color=CV)
        ax.axvline(0, color=MUTED, lw=1)
        for i, val in enumerate(d):
            ax.text(
                val + (0.002 if val >= 0 else -0.002),
                i,
                f"{val:+.4f}",
                va="center",
                ha="left" if val >= 0 else "right",
                fontsize=7,
                color=TEXT,
            )
        ax.set_yticks(y, labels)
        ax.set_title(f"Change in {title}", fontsize=9)
        ax.grid(axis="y", visible=False)
        lim = max(abs(min(d)), abs(max(d))) * 2.4 or 0.01
        ax.set_xlim(-lim, lim)
    axes[0].set_ylabel("feature group removed")
    fig.suptitle(
        "Ablations (cross-validation only): removing the shape group costs the most",
        color=TEXT,
        fontsize=10,
    )
    return _save(fig, out_dir / "ablations.png")


FIGURES = (fig_reliability, fig_confusion, fig_labels, fig_baselines, fig_ablations)


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0] if __doc__ else None)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args(argv)
    results_dir = load_settings().results_dir
    out_dir = args.out or results_dir / "figures"
    out_dir.mkdir(parents=True, exist_ok=True)
    r = load(results_dir)
    for f in FIGURES:
        print(f(r, out_dir))


if __name__ == "__main__":
    main()
