"""Benchmark v1 pair generator.

For every base table it builds a small family of tables from seeded mutation chains and
records PAIRS between them as recipes (base id + steps + seeds), never as data:

- parent_child: root -> mutated child (PARENT_OF), labels from the mutation chain.
- grandparent: root -> grandchild through an intermediate table (PARENT_OF, kind
  "grandparent"); the two direct links are also emitted as parent_child pairs.
- sibling: two different children of the same root (SIBLING).
- merge: one part of a row split -> the concatenation of both parts (PARENT_OF, MERGE).
- false_friend: root vs a table with the same schema and independently drawn values
  (UNRELATED; a hard negative).
- unrelated: tables from two different families in the same split (UNRELATED).

Splits are assigned per family before any pair is built (benchmark/split.py).
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from benchmark import mutations as m
from benchmark.base_tables import BaseTable, Registry
from benchmark.recipes import (
    FalseFriendMethod,
    PairRecipe,
    SplitPart,
    StepSpec,
    TableRef,
    stable_int,
)
from benchmark.split import split_of_tables

ROOT_MAX_ROWS = 20_000  # larger tables are sampled once to this size; the sample IS the root
MIN_CHILD_ROWS = 30
MAX_CATEGORIES = 50  # a column with more distinct values is not treated as categorical
MAX_ONE_HOT = 10
SCALE_FACTORS = (0.001, 0.01, 0.1, 10.0, 100.0, 1000.0, 2.54, 0.453592)


@dataclass(frozen=True)
class GenConfig:
    seed: int = 20260101
    parent_child_per_base: int = 6
    grandparent_per_base: int = 1
    sibling_per_base: int = 2
    merge_per_base: int = 1
    false_friend_per_base: int = 1
    unrelated_per_base: int = 2
    exact_copy_rate: float = 0.08
    chain_length_weights: tuple[float, ...] = (0.5, 0.35, 0.15)  # 1, 2 or 3 steps
    root_max_rows: int = ROOT_MAX_ROWS
    false_friend_method: FalseFriendMethod = "quantile-v2"


@dataclass
class GenReport:
    n_bases_used: int = 0
    skipped: dict[str, str] = field(default_factory=dict)  # base id -> reason
    chain_failures: int = 0


# ----------------------------------------------------------------------------- loading


def normalize_frame(df: pd.DataFrame) -> pd.DataFrame:
    """Make dtypes the mutation library understands: category/object -> pandas string."""
    out = df.copy()
    for col in out.columns:
        s = out[col]
        text = s.dtype == object or pd.api.types.is_string_dtype(s.dtype)
        if isinstance(s.dtype, pd.CategoricalDtype) or (text and str(s.dtype) != "string"):
            out[col] = s.astype("string")
    out.columns = [str(c) for c in out.columns]
    return out.reset_index(drop=True)


def root_ref(table: BaseTable, cfg: GenConfig) -> TableRef:
    """The root of a base table's family. Large tables are sampled once (no label)."""
    root_steps: list[StepSpec] = []
    if table.n_rows > cfg.root_max_rows:
        frac = round(cfg.root_max_rows / table.n_rows, 6)
        root_steps.append(StepSpec(name="sample_rows", params={"frac": frac}))
    return TableRef(
        base_id=table.id,
        root_steps=root_steps,
        root_seed=stable_int(cfg.seed, "root", table.id),
    )


# ----------------------------------------------------------------------------- column kinds


def _is_numeric(s: pd.Series) -> bool:
    return bool(pd.api.types.is_numeric_dtype(s) and not pd.api.types.is_bool_dtype(s))


def numeric_columns(df: pd.DataFrame, target: str | None) -> list[str]:
    return [
        c
        for c in df.columns
        if c != target and _is_numeric(df[c]) and df[c].nunique(dropna=True) >= 2
    ]


def categorical_columns(df: pd.DataFrame, target: str | None) -> list[str]:
    return [
        c
        for c in df.columns
        if c != target
        and not pd.api.types.is_float_dtype(df[c])
        and 2 <= df[c].nunique(dropna=True) <= MAX_CATEGORIES
    ]


def target_is_categorical(df: pd.DataFrame, target: str | None) -> bool:
    return (
        target is not None
        and target in df.columns
        and not pd.api.types.is_float_dtype(df[target])
        and 2 <= df[target].nunique(dropna=True) <= MAX_CATEGORIES
    )


# ----------------------------------------------------------------------------- proposals


def _r(x: float) -> float:
    return float(round(x, 4))


def propose_step(
    df: pd.DataFrame, target: str | None, rng: np.random.Generator, touched: set[str]
) -> StepSpec | None:
    """Pick one applicable mutation with parameters. Columns already changed are avoided."""
    num = [c for c in numeric_columns(df, target) if c not in touched]
    cat = [c for c in categorical_columns(df, target) if c not in touched]
    cat_text = [c for c in cat if not _is_numeric(df[c]) and not pd.api.types.is_bool_dtype(df[c])]
    non_target = [c for c in df.columns if c != target]

    options: list[tuple[float, Callable[[], StepSpec]]] = []
    if len(df) >= 2 * MIN_CHILD_ROWS:
        options.append(
            (2.0, lambda: StepSpec(name="sample_rows", params={"frac": _r(rng.uniform(0.3, 0.9))}))
        )
        if num or cat:
            options.append(
                (
                    1.5,
                    lambda: StepSpec(
                        name="filter_rows",
                        params={
                            "column": str(rng.choice(num + cat)),
                            "keep_frac": _r(rng.uniform(0.3, 0.9)),
                        },
                    ),
                )
            )
    if len(non_target) >= 3:

        def drop() -> StepSpec:
            k = int(rng.integers(1, max(2, int(0.3 * len(non_target)) + 1)))
            k = min(k, len(non_target) - 2)
            cols = sorted(str(c) for c in rng.choice(non_target, size=k, replace=False))
            return StepSpec(name="drop_columns", params={"columns": cols})

        options.append((2.0, drop))
    if "row_id" not in df.columns:
        options.append((0.5, lambda: StepSpec(name="add_id_column", params={"name": "row_id"})))
    if num:

        def round_step() -> StepSpec:
            col = str(rng.choice(num))
            std = float(df[col].std(ddof=0))
            exp = math.floor(math.log10(std)) if std > 0 and math.isfinite(std) else 0
            step = float(10.0 ** max(min(exp, 6), -6))
            return StepSpec(name="round_numeric", params={"column": col, "step": step})

        options.append((1.5, round_step))
        options.append(
            (
                1.0,
                lambda: StepSpec(
                    name="scale_numeric",
                    params={
                        "column": str(rng.choice(num)),
                        "factor": float(rng.choice(SCALE_FACTORS)),
                    },
                ),
            )
        )
        options.append(
            (0.7, lambda: StepSpec(name="standardize", params={"column": str(rng.choice(num))}))
        )
        options.append(
            (
                0.7,
                lambda: StepSpec(
                    name="bin_numeric",
                    params={
                        "column": str(rng.choice(num)),
                        "n_bins": int(rng.integers(3, 11)),
                        "strategy": str(rng.choice(["uniform", "quantile"])),
                    },
                ),
            )
        )
        options.append(
            (
                1.0,
                lambda: StepSpec(
                    name="add_gaussian_noise",
                    params={
                        "column": str(rng.choice(num)),
                        "rel_scale": _r(rng.uniform(0.01, 0.2)),
                    },
                ),
            )
        )
    if cat:
        options.append(
            (
                1.0,
                lambda: StepSpec(name="recode_categories", params={"column": str(rng.choice(cat))}),
            )
        )
    if cat_text:
        options.append(
            (
                0.7,
                lambda: StepSpec(
                    name="integer_encode",
                    params={
                        "column": str(rng.choice(cat_text)),
                        "order": str(rng.choice(["sorted", "random"])),
                    },
                ),
            )
        )
        small = [c for c in cat_text if df[c].nunique(dropna=True) <= MAX_ONE_HOT]
        if small:
            options.append(
                (0.5, lambda: StepSpec(name="one_hot", params={"column": str(rng.choice(small))}))
            )
    if target_is_categorical(df, target) and target not in touched:
        assert target is not None
        options.append(
            (
                1.0,
                lambda: StepSpec(
                    name="change_target",
                    params={
                        "target": target,
                        "mode": str(rng.choice(["relabel", "binarize", "merge"])),
                    },
                ),
            )
        )
    if not options:
        return None
    weights = np.array([w for w, _ in options])
    pick = int(rng.choice(len(options), p=weights / weights.sum()))
    return options[pick][1]()


def _columns_touched(spec: StepSpec) -> set[str]:
    p = spec.params
    if "column" in p:
        return {str(p["column"])}
    if "target" in p:
        return {str(p["target"])}
    return set()


def _compose(df: pd.DataFrame, steps: list[StepSpec], seed: int) -> m.MutationResult:
    fns = [(getattr(m, s.name), s.params) for s in steps]
    return m.compose(df, np.random.default_rng(seed), fns)


def sample_chain(
    root: pd.DataFrame,
    target: str | None,
    seed: int,
    n_steps: int,
    rng: np.random.Generator,
    prefix: list[StepSpec] | None = None,
) -> tuple[list[StepSpec], frozenset[m.Label]] | None:
    """Sample ``n_steps`` new steps after ``prefix`` that replay cleanly with ``seed``.

    Each candidate step is checked by replaying the whole chain from the root with the same
    seed, so the recipe rebuilds exactly the table that was checked. Returns the new steps
    and the labels of prefix + new steps, or None if no valid chain was found.
    """
    steps = list(prefix or [])
    current = _compose(root, steps, seed).child if steps else root
    touched: set[str] = set().union(*(_columns_touched(s) for s in steps)) if steps else set()
    added = 0
    for _ in range(n_steps * 8):
        if added == n_steps:
            break
        spec = propose_step(current, target, rng, touched)
        if spec is None:
            break
        try:
            result = _compose(root, [*steps, spec], seed)
        except (ValueError, TypeError, KeyError):
            continue
        if len(result.child) < MIN_CHILD_ROWS or result.child.shape[1] < 2:
            continue
        steps.append(spec)
        touched |= _columns_touched(spec)
        current = result.child
        added += 1
    if added < n_steps:
        return None
    labels = _compose(root, steps, seed).labels
    return steps[len(prefix or []) :], labels


def _chain_length(cfg: GenConfig, rng: np.random.Generator) -> int:
    w = np.array(cfg.chain_length_weights)
    return int(rng.choice(len(w), p=w / w.sum())) + 1


def _labels(ls: frozenset[m.Label] | set[m.Label]) -> list[str]:
    return sorted(str(x) for x in ls)


def _pair_id(kind: str, a: TableRef, b: TableRef) -> str:
    return f"{kind}-{stable_int(kind, a.key(), b.key()) % 10**12:012d}"


# ----------------------------------------------------------------------------- per base


def pairs_for_base(
    table: BaseTable,
    root: pd.DataFrame,
    split: str,
    cfg: GenConfig,
    report: GenReport,
) -> tuple[list[PairRecipe], list[TableRef]]:
    """All within-family pairs for one base table, plus the table refs made (for negatives)."""
    rref = root_ref(table, cfg)
    target = table.target if table.target in root.columns else None
    fam = [table.family_id]
    pairs: list[PairRecipe] = []
    made: list[TableRef] = [rref]

    def child(tag: str, i: int, n_steps: int | None = None) -> tuple[TableRef, list[str]] | None:
        seed = stable_int(cfg.seed, table.id, tag, i)
        rng = np.random.default_rng(seed)
        if tag == "pc" and rng.random() < cfg.exact_copy_rate:
            steps = [StepSpec(name="shuffle")]
            return rref.model_copy(update={"steps": steps, "seed": seed}), ["EXACT_COPY"]
        got = sample_chain(root, target, seed, n_steps or _chain_length(cfg, rng), rng)
        if got is None:
            report.chain_failures += 1
            return None
        steps, labels = got
        return rref.model_copy(update={"steps": steps, "seed": seed}), _labels(labels)

    for i in range(cfg.parent_child_per_base):
        c = child("pc", i)
        if c is not None:
            ref, labels = c
            made.append(ref)
            pairs.append(
                PairRecipe(
                    pair_id=_pair_id("parent_child", rref, ref),
                    kind="parent_child",
                    edge="PARENT_OF",
                    a=rref,
                    b=ref,
                    labels=labels,
                    family_ids=fam,
                    split=split,
                )
            )

    for i in range(cfg.grandparent_per_base):
        seed = stable_int(cfg.seed, table.id, "gp", i)
        rng = np.random.default_rng(seed)
        first = sample_chain(root, target, seed, _chain_length(cfg, rng), rng)
        if first is None:
            report.chain_failures += 1
            continue
        p_steps, p_labels = first
        second = sample_chain(root, target, seed, _chain_length(cfg, rng), rng, prefix=p_steps)
        if second is None:
            report.chain_failures += 1
            continue
        c_steps, c_labels = second
        # The intermediate replays the prefix with the grandchild's seed, so it is exactly
        # the table the grandchild was derived from.
        mid = rref.model_copy(update={"steps": p_steps, "seed": seed})
        grand = rref.model_copy(update={"steps": p_steps + c_steps, "seed": seed})
        mid_df = _compose(root, p_steps, seed).child
        link_labels = _compose(mid_df, c_steps, seed).labels
        made += [mid, grand]
        for kind, a, b, labels in (
            ("parent_child", rref, mid, _labels(p_labels)),
            ("parent_child", mid, grand, _labels(link_labels)),
            ("grandparent", rref, grand, _labels(c_labels)),
        ):
            pairs.append(
                PairRecipe(
                    pair_id=_pair_id(kind, a, b),
                    kind=kind,  # type: ignore[arg-type]
                    edge="PARENT_OF",
                    a=a,
                    b=b,
                    labels=labels,
                    family_ids=fam,
                    split=split,
                )
            )

    for i in range(cfg.sibling_per_base):
        c1, c2 = child("sib", 2 * i), child("sib", 2 * i + 1)
        if c1 is None or c2 is None:
            continue
        made += [c1[0], c2[0]]
        pairs.append(
            PairRecipe(
                pair_id=_pair_id("sibling", c1[0], c2[0]),
                kind="sibling",
                edge="SIBLING",
                a=c1[0],
                b=c2[0],
                labels=[],
                family_ids=fam,
                split=split,
            )
        )

    if len(root) >= 2 * MIN_CHILD_ROWS:
        for i in range(cfg.merge_per_base):
            seed = stable_int(cfg.seed, table.id, "merge", i)
            rng = np.random.default_rng(seed)
            frac = _r(rng.uniform(0.3, 0.5))
            parts = [
                rref.model_copy(update={"split": SplitPart(test_frac=frac, part=p, seed=seed)})
                for p in ("train", "test")
            ]
            merged = TableRef(
                base_id=table.id, root_seed=rref.root_seed, merge_of=parts, seed=seed + 1
            )
            made += [*parts, merged]
            pairs.append(
                PairRecipe(
                    pair_id=_pair_id("merge", parts[0], merged),
                    kind="merge",
                    edge="PARENT_OF",
                    a=parts[0],
                    b=merged,
                    labels=["MERGE"],
                    family_ids=fam,
                    split=split,
                )
            )

    for i in range(cfg.false_friend_per_base):
        seed = stable_int(cfg.seed, table.id, "ff", i)
        ff = rref.model_copy(
            update={
                "false_friend": True,
                "false_friend_method": cfg.false_friend_method,
                "seed": seed,
            }
        )
        pairs.append(
            PairRecipe(
                pair_id=_pair_id("false_friend", rref, ff),
                kind="false_friend",
                edge="UNRELATED",
                a=rref,
                b=ff,
                labels=[],
                family_ids=fam,
                split=split,
            )
        )
    return pairs, made


# ----------------------------------------------------------------------------- whole benchmark


Loader = Callable[[BaseTable], pd.DataFrame]


def generate(
    registry: Registry, load: Loader, cfg: GenConfig = GenConfig()
) -> tuple[list[PairRecipe], GenReport, dict[str, str]]:
    """Build all pairs. ``load`` returns a base table's frame (normalize_frame applied).

    Returns (pairs, report, split of each base table id).
    """
    from benchmark.recipes import materialize_root

    split_of = split_of_tables(registry)
    report = GenReport()
    pairs: list[PairRecipe] = []
    refs_by_base: dict[str, list[TableRef]] = {}
    by_id = {t.id: t for t in registry.tables}

    for table in sorted(registry.tables, key=lambda t: t.id):
        try:
            rref = root_ref(table, cfg)
            root = materialize_root(rref, lambda _bid, t=table: load(t))  # type: ignore[misc]
        except Exception as exc:  # one bad table must not stop the build
            report.skipped[table.id] = f"load failed: {type(exc).__name__}: {str(exc)[:80]}"
            continue
        if len(root) < 2 * MIN_CHILD_ROWS or root.shape[1] < 2:
            report.skipped[table.id] = "too small after loading"
            continue
        base_pairs, made = pairs_for_base(table, root, split_of[table.id], cfg, report)
        pairs += base_pairs
        refs_by_base[table.id] = made
        report.n_bases_used += 1

    # Unrelated pairs: partner from a different family in the SAME split.
    for base_id in sorted(refs_by_base):
        table = by_id[base_id]
        split = split_of[base_id]
        partners = sorted(
            b
            for b in refs_by_base
            if split_of[b] == split and by_id[b].family_id != table.family_id
        )
        if not partners:
            continue
        rng = np.random.default_rng(stable_int(cfg.seed, base_id, "unrelated"))
        for _ in range(cfg.unrelated_per_base):
            other = str(rng.choice(partners))
            mine = refs_by_base[base_id][int(rng.integers(len(refs_by_base[base_id])))]
            theirs = refs_by_base[other][int(rng.integers(len(refs_by_base[other])))]
            pairs.append(
                PairRecipe(
                    pair_id=_pair_id("unrelated", mine, theirs),
                    kind="unrelated",
                    edge="UNRELATED",
                    a=mine,
                    b=theirs,
                    labels=[],
                    family_ids=sorted({table.family_id, by_id[other].family_id}),
                    split=split,
                )
            )
    return pairs, report, split_of


def summarize(pairs: list[PairRecipe]) -> dict[str, Any]:
    """Counts by split, kind, edge and label. Recipes only: no data is loaded."""
    from collections import Counter

    out: dict[str, Any] = {"n_pairs": len(pairs)}
    out["by_split"] = dict(sorted(Counter(p.split for p in pairs).items()))
    out["by_split_kind"] = {
        s: dict(sorted(Counter(p.kind for p in pairs if p.split == s).items()))
        for s in sorted({p.split for p in pairs})
    }
    out["by_edge"] = dict(sorted(Counter(p.edge for p in pairs).items()))
    out["by_label"] = dict(sorted(Counter(lab for p in pairs for lab in p.labels).items()))
    out["chain_length"] = dict(
        sorted(Counter(len(p.b.steps) for p in pairs if p.edge == "PARENT_OF").items())
    )
    fams: Mapping[str, set[str]] = {
        s: {f for p in pairs if p.split == s for f in p.family_ids} for s in out["by_split"]
    }
    out["families_by_split"] = {s: len(v) for s, v in fams.items()}
    return out
