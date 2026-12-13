"""Spot-check sheet: 30 pairs for the owner to check by hand (Phase 1 human checkpoint).

Pairs come from train and val only, never test. The sheet shows for each table its shape and,
per column, the name, dtype, number of missing values and number of distinct values. It never
shows a cell value. The owner checks that the labels and edge fit what the steps did.

Usage: ``uv run python -m benchmark.spot_check [--version v1] [--n 30]``
"""

from __future__ import annotations

import argparse
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pandas as pd

from benchmark.manifest import MANIFEST_ROOT, load_split, verify_manifest
from benchmark.recipes import PairRecipe, TableRef, materialize, stable_int

MAX_COLS_SHOWN = 15


def choose_pairs(pairs: list[PairRecipe], n: int, seed: int) -> list[PairRecipe]:
    """Pick ``n`` pairs from train/val, spread across kinds, deterministically."""
    pool = sorted((p for p in pairs if p.split in ("train", "val")), key=lambda p: p.pair_id)
    if any(p.split == "test" for p in pairs):
        raise ValueError("spot check must not see test pairs")
    rng = np.random.default_rng(seed)
    kinds = sorted({p.kind for p in pool})
    by_kind = {k: [p for p in pool if p.kind == k] for k in kinds}
    for k in kinds:
        rng.shuffle(by_kind[k])
    chosen: list[PairRecipe] = []
    while len(chosen) < min(n, len(pool)):
        for k in kinds:
            if by_kind[k] and len(chosen) < n:
                chosen.append(by_kind[k].pop())
    return chosen


def describe_columns(df: pd.DataFrame) -> list[str]:
    """One markdown row per column: name, dtype, missing count, distinct count."""
    rows = []
    for col in list(df.columns)[:MAX_COLS_SHOWN]:
        s = df[col]
        rows.append(f"| `{col}` | {s.dtype} | {int(s.isna().sum())} | {int(s.nunique())} |")
    if df.shape[1] > MAX_COLS_SHOWN:
        rows.append(f"| ... {df.shape[1] - MAX_COLS_SHOWN} more columns | | | |")
    return rows


def _steps(ref: TableRef) -> str:
    if ref.merge_of is not None:
        return "concat_rows of " + " + ".join(_steps(p) for p in ref.merge_of)
    parts = [f"{s.name}({s.params})" for s in ref.root_steps]
    if ref.split is not None:
        parts.append(f"split_rows(test_frac={ref.split.test_frac}) -> {ref.split.part}")
    if ref.false_friend:
        parts.append("synthesize_like (independent values, same schema)")
    parts += [f"{s.name}({dict(s.params)})" for s in ref.steps]
    return " -> ".join(parts) if parts else "(root, unchanged)"


def render(
    pairs: list[PairRecipe], load: Callable[[str], pd.DataFrame], names: dict[str, str]
) -> str:
    out = [
        "# Phase 1 spot check: 30 benchmark pairs",
        "",
        "For each pair, check that the **edge** and **labels** fit the steps and the two",
        "column summaries. Tick the box if it fits, or write what is wrong. Column summaries",
        "show names, dtypes, missing counts and distinct counts only, never cell values.",
        "",
    ]
    for i, p in enumerate(pairs, 1):
        a, b = materialize(p.a, load), materialize(p.b, load)
        out += [
            f"## {i}. `{p.pair_id}` ({p.split})",
            "",
            f"- Kind: **{p.kind}**. Edge: **{p.edge}**. Labels: **{', '.join(p.labels) or '-'}**",
            f"- A: {names.get(p.a.base_id, p.a.base_id)} (`{p.a.base_id}`), "
            f"{a.shape[0]} rows x {a.shape[1]} cols. Recipe: {_steps(p.a)}",
            f"- B: {names.get(p.b.base_id, p.b.base_id)} (`{p.b.base_id}`), "
            f"{b.shape[0]} rows x {b.shape[1]} cols. Recipe: {_steps(p.b)}",
            "",
            "| A column | dtype | missing | distinct |",
            "|---|---|---|---|",
            *describe_columns(a),
            "",
            "| B column | dtype | missing | distinct |",
            "|---|---|---|---|",
            *describe_columns(b),
            "",
            "- [ ] Edge and labels look right. Notes:",
            "",
        ]
    return "\n".join(out)


def main(argv: list[str] | None = None) -> int:
    from benchmark.base_tables import load_registry
    from benchmark.build_benchmark import CachedLoader
    from datasetdna.config import load_settings
    from datasetdna.results import stamp

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--version", default="v1")
    parser.add_argument("--n", type=int, default=30)
    args = parser.parse_args(argv)

    settings = load_settings()
    provenance = stamp(settings.seed)
    out_dir = MANIFEST_ROOT / args.version
    verify_manifest(out_dir)
    pairs = load_split(out_dir, "train") + load_split(out_dir, "val")
    chosen = choose_pairs(pairs, args.n, stable_int(settings.seed, "spot-check"))
    registry = load_registry()
    loader = CachedLoader({t.id: t for t in registry.tables}, settings.data_cache_dir)
    names = {t.id: t.name for t in registry.tables}
    body = render(chosen, loader, names)
    header = (
        f"<!-- provenance: git_sha={provenance['git_sha']} git_dirty={provenance['git_dirty']} "
        f"seed={provenance['seed']} created_utc={provenance['created_utc']} -->\n"
    )
    path = Path(settings.results_dir) / f"phase1_spot_check_{args.version}.md"
    path.write_text(header + body + "\n", encoding="utf-8")
    print(f"wrote {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
