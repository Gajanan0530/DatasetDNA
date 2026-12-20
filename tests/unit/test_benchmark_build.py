"""Tests for split.py, generate.py and manifest.py on small in-memory tables (no network)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from benchmark.base_tables import BaseTable, Registry
from benchmark.generate import (
    GenConfig,
    GenReport,
    generate,
    normalize_frame,
    propose_step,
    root_ref,
    sample_chain,
    summarize,
)
from benchmark.manifest import (
    FROZEN_NAME,
    ManifestExistsError,
    ManifestIntegrityError,
    load_split,
    verify_manifest,
    write_manifest,
)
from benchmark.recipes import PairRecipe, materialize
from benchmark.split import assign_family_splits, check_no_family_leak
from tests.tables import make_table

# ----------------------------------------------------------------------------- fixtures


def _table(i: int, family: str, n_rows: int = 200) -> BaseTable:
    return BaseTable(
        id=f"openml:{i}",
        hub="openml",
        hub_id=i,
        name=f"t{i}",
        version=1,
        licence="Public",
        publishable=False,
        upload_date="2020-01-01",
        target="label",
        n_rows=n_rows,
        n_cols=5,
        parquet_url=f"https://data.openml.org/{i}.pq",
        family_id=family,
    )


# 12 base tables in 10 families (two families hold two tables each).
FAMS = ["fA", "fA", "fB", "fB", "fC", "fD", "fE", "fF", "fG", "fH", "fI", "fJ"]
REGISTRY = Registry(source="test", tables=[_table(i + 1, f) for i, f in enumerate(FAMS)])
FRAMES = {t.id: make_table(200, seed=t.hub_id) for t in REGISTRY.tables}
CFG = GenConfig(seed=7)
Built = tuple[list[PairRecipe], GenReport, dict[str, str]]


def load_base(t: BaseTable) -> pd.DataFrame:
    return FRAMES[t.id].copy()


def load_by_id(base_id: str) -> pd.DataFrame:
    return FRAMES[base_id].copy()


@pytest.fixture(scope="module")
def built() -> Built:
    return generate(REGISTRY, load_base, CFG)


# ----------------------------------------------------------------------------- split


def test_family_split_is_deterministic_and_order_free() -> None:
    sizes = {f"f{i}": 1 + i % 3 for i in range(60)}
    a = assign_family_splits(sizes)
    b = assign_family_splits(dict(reversed(list(sizes.items()))))
    assert a == b
    assert set(a.values()) == {"train", "val", "test"}


def test_family_split_shares_are_close_to_target() -> None:
    sizes = {f"f{i}": 1 for i in range(200)}
    split = assign_family_splits(sizes)
    counts = {s: sum(v == s for v in split.values()) for s in ("train", "val", "test")}
    assert counts == {"train": 140, "val": 30, "test": 30}


def test_split_salt_changes_assignment() -> None:
    sizes = {f"f{i}": 1 for i in range(50)}
    assert assign_family_splits(sizes) != assign_family_splits(sizes, salt="other")


def test_bad_fractions_rejected() -> None:
    with pytest.raises(ValueError):
        assign_family_splits({"f": 1}, fractions={"train": 0.5, "val": 0.5})


def test_leak_check_raises() -> None:
    check_no_family_leak([("train", ["a"]), ("train", ["a", "b"]), ("val", ["c"])])
    with pytest.raises(AssertionError):
        check_no_family_leak([("train", ["a"]), ("test", ["a"])])


# ----------------------------------------------------------------------------- generator


def test_normalize_frame_turns_category_and_object_into_string() -> None:
    df = pd.DataFrame({"c": pd.Categorical(["x", "y"]), "o": ["a", "b"], 3: [1, 2]})
    out = normalize_frame(df)
    assert str(out["c"].dtype) == "string" and str(out["o"].dtype) == "string"
    assert list(out.columns) == ["c", "o", "3"]


def test_root_ref_caps_large_tables() -> None:
    small, big = _table(1, "f"), _table(2, "f", n_rows=100_000)
    assert root_ref(small, CFG).root_steps == []
    step = root_ref(big, GenConfig(root_max_rows=20_000)).root_steps[0]
    assert step.name == "sample_rows" and step.params["frac"] == pytest.approx(0.2)


def test_propose_step_never_targets_touched_columns() -> None:
    df = make_table(200)
    rng = np.random.default_rng(0)
    touched = {"age", "income", "city", "score", "label"}
    for _ in range(50):
        spec = propose_step(df, "label", rng, touched)
        assert spec is not None
        assert spec.params.get("column") not in touched
        assert "target" not in spec.params


def test_propose_step_never_drops_target() -> None:
    df = make_table(200)
    rng = np.random.default_rng(1)
    for _ in range(200):
        spec = propose_step(df, "label", rng, set())
        assert spec is not None
        if spec.name == "drop_columns":
            assert "label" not in spec.params["columns"]
            assert len(spec.params["columns"]) <= df.shape[1] - 3


def test_sample_chain_replays_exactly() -> None:
    df = make_table(300)
    got = sample_chain(df, "label", seed=11, n_steps=3, rng=np.random.default_rng(11))
    assert got is not None
    steps, labels = got
    assert len(steps) == 3 and labels
    from benchmark.recipes import TableRef

    ref = TableRef(base_id="openml:1", root_seed=0, steps=steps, seed=11)
    a = materialize(ref, lambda _b: df.copy())
    b = materialize(ref, lambda _b: df.copy())
    pd.testing.assert_frame_equal(a, b)


def test_generate_is_deterministic(built: Built) -> None:
    pairs, _, _ = built
    again, _, _ = generate(REGISTRY, load_base, CFG)
    assert [p.model_dump() for p in pairs] == [p.model_dump() for p in again]


def test_generate_covers_all_kinds_and_no_leak(built: Built) -> None:
    pairs, report, split_of = built
    assert report.n_bases_used == len(REGISTRY.tables)
    assert {p.kind for p in pairs} == {
        "parent_child",
        "grandparent",
        "sibling",
        "merge",
        "false_friend",
        "unrelated",
    }
    check_no_family_leak([(p.split, p.family_ids) for p in pairs])
    for p in pairs:
        assert p.split == split_of[p.a.base_id] == split_of[p.b.base_id]
    assert len({p.pair_id for p in pairs}) == len(pairs)


def test_unrelated_pairs_cross_families(built: Built) -> None:
    pairs, _, _ = built
    fam = {t.id: t.family_id for t in REGISTRY.tables}
    for p in pairs:
        if p.kind == "unrelated":
            assert fam[p.a.base_id] != fam[p.b.base_id]
            assert p.edge == "UNRELATED" and p.labels == []


def test_labels_and_edges_are_consistent(built: Built) -> None:
    pairs, _, _ = built
    for p in pairs:
        if p.edge == "PARENT_OF":
            assert p.labels, p.pair_id
        else:
            assert p.labels == []
        if p.kind == "merge":
            assert p.labels == ["MERGE"]
        if "EXACT_COPY" in p.labels:
            assert p.labels == ["EXACT_COPY"]


def test_every_pair_materializes_and_child_follows_labels(built: Built) -> None:
    pairs, _, _ = built
    for p in pairs:
        a, b = materialize(p.a, load_by_id), materialize(p.b, load_by_id)
        assert len(a) >= 1 and len(b) >= 1
        if p.labels == ["ROW_SUBSET"]:
            assert len(b) < len(a)
        if p.labels == ["COLUMN_SUBSET"]:
            assert set(b.columns) < set(a.columns)
        if p.labels == ["EXACT_COPY"]:
            b = b[list(a.columns)]  # shuffle may reorder columns as well as rows
            pd.testing.assert_frame_equal(
                a.sort_values(list(a.columns)).reset_index(drop=True),
                b.sort_values(list(b.columns)).reset_index(drop=True),
            )


def test_params_hold_no_cell_values(built: Built) -> None:
    pairs, _, _ = built
    cells = {str(v) for df in FRAMES.values() for col in ("city",) for v in df[col].dropna()}
    for p in pairs:
        for ref in (p.a, p.b):
            for s in ref.steps + ref.root_steps:
                for v in s.params.values():
                    vals = v if isinstance(v, list) else [v]
                    assert not ({str(x) for x in vals} & cells), (p.pair_id, s)


def test_summarize_counts(built: Built) -> None:
    pairs, _, _ = built
    s = summarize(pairs)
    assert s["n_pairs"] == len(pairs)
    assert sum(s["by_split"].values()) == len(pairs)
    assert sum(s["by_edge"].values()) == len(pairs)


# ----------------------------------------------------------------------------- manifest


def test_manifest_roundtrip_and_freeze(built: Built, tmp_path: Path) -> None:
    pairs, _, _ = built
    out = tmp_path / "v1"
    manifest = write_manifest(pairs, out, {"version": "v1"})
    assert sum(info["n_pairs"] for info in manifest["splits"].values()) == len(pairs)
    verify_manifest(out)
    loaded = [p for s in ("train", "val", "test") for p in load_split(out, s)]
    assert sorted(p.pair_id for p in loaded) == sorted(p.pair_id for p in pairs)
    with pytest.raises(ManifestExistsError):
        write_manifest(pairs, out, {"version": "v1"})


def test_manifest_detects_tampering(built: Built, tmp_path: Path) -> None:
    pairs, _, _ = built
    out = tmp_path / "v1"
    write_manifest(pairs, out, {})
    with (out / "test.jsonl").open("a", encoding="utf-8") as fh:
        fh.write("\n")
    with pytest.raises(ManifestIntegrityError):
        verify_manifest(out)


def test_manifest_frozen_hash_file_checked(built: Built, tmp_path: Path) -> None:
    pairs, _, _ = built
    out = tmp_path / "v1"
    write_manifest(pairs, out, {})
    (out / FROZEN_NAME).write_text("0" * 64 + "  test.jsonl\n", encoding="utf-8")
    with pytest.raises(ManifestIntegrityError):
        verify_manifest(out)


def test_manifest_refuses_leaky_pairs(built: Built, tmp_path: Path) -> None:
    pairs, _, _ = built
    leaky = [*pairs, pairs[0].model_copy(update={"pair_id": "x", "split": "test"})]
    if pairs[0].split == "test":
        leaky[-1] = pairs[0].model_copy(update={"pair_id": "x", "split": "train"})
    with pytest.raises(AssertionError):
        write_manifest(leaky, tmp_path / "v1", {})
    assert not (tmp_path / "v1").exists()


# ----------------------------------------------------------------------------- spot check


def test_spot_check_uses_no_test_pairs_and_shows_no_cells(built: Built) -> None:
    from benchmark.spot_check import choose_pairs, render

    pairs, _, _ = built
    pool = [p for p in pairs if p.split != "test"]
    chosen = choose_pairs(pool, 30, seed=1)
    assert len(chosen) == min(30, len(pool))
    assert chosen == choose_pairs(pool, 30, seed=1)
    assert len({p.kind for p in chosen}) >= 5
    with pytest.raises(ValueError):
        choose_pairs(pairs, 30, seed=1)
    text = render(chosen[:5], load_by_id, {})
    for city in ("Paris", "München", "Lagos"):
        assert city not in text


def test_manifests_are_exempt_from_line_ending_conversion() -> None:
    """On Windows, git's CRLF conversion broke the manifest hashes. .gitattributes must stop it."""
    import shutil
    import subprocess

    if shutil.which("git") is None:
        pytest.skip("git not installed")
    out = subprocess.run(
        ["git", "check-attr", "text", "--", "benchmark/manifests/v1/test.jsonl"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    assert out.strip().endswith("text: unset"), out
