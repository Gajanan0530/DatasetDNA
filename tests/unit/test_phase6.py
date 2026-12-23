"""Tests for the Phase 6 scripts: real-family scoring, hand check, sketching helpers."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import yaml

from benchmark import real_families as rf
from datasetdna.config import load_settings
from eval import phase6_hand_check as hc
from eval import phase6_real_families as p6
from eval import phase6_sketch as s6


def _s(a: str, b: str, p: float, direction: str = "UNDETERMINED") -> p6.Scored:
    return p6.Scored(a=a, b=b, p_related=p, edge="PARENT_OF", p_a_is_parent=0.5,
                     direction=direction, labels={"TARGET_CHANGE": 0.7})  # fmt: skip


def _fams() -> rf.RealFamilies:
    return rf.RealFamilies.model_validate(
        {
            "version": 1,
            "families": [
                {"id": "f1", "evidence": ["same_name"],
                 "members": ["openml:1", "openml:2", "uci:3"],
                 "derivations": [{"parent": "openml:2", "child": "openml:1",
                                  "label": "TARGET_CHANGE", "source": "OpenML description x"}]},
                {"id": "f2", "evidence": ["issue167"], "members": ["openml:5", "openml:6"]},
            ],
            "excluded": [{"members": ["openml:8", "openml:9"], "reason": "shared URL only"}],
        }
    )  # fmt: skip


def test_pair_key_and_retrieval() -> None:
    assert p6.pair_key("uci:3", "openml:1") == ("openml:1", "uci:3")
    cands = {"openml:1": ["openml:2"], "openml:2": []}
    assert p6.retrieved(cands, "openml:2", "openml:1")
    assert not p6.retrieved(cands, "openml:1", "uci:3")
    assert p6.candidate_pairs(cands) == {("openml:1", "openml:2")}


def test_oriented_direction_is_relative_to_the_documented_parent() -> None:
    s = _s("openml:1", "openml:2", 0.9, "B_IS_PARENT")
    assert p6.oriented_direction(s, "openml:2") == "A_IS_PARENT"  # right
    assert p6.oriented_direction(s, "openml:1") == "B_IS_PARENT"  # wrong
    assert p6.oriented_direction(_s("openml:1", "openml:2", 0.9), "openml:2") == "UNDETERMINED"


def test_family_block_counts_found_pairs_per_group() -> None:
    fams = _fams()
    scored = {
        ("openml:1", "openml:2"): _s("openml:1", "openml:2", 0.9),
        ("openml:1", "uci:3"): _s("openml:1", "uci:3", 0.2),
        ("openml:2", "uci:3"): _s("openml:2", "uci:3", 0.8),
        ("openml:5", "openml:6"): _s("openml:5", "openml:6", 0.95),
    }
    cands = {"openml:1": ["openml:2", "uci:3"], "openml:5": ["openml:6"]}
    sketched = {"openml:1", "openml:2", "uci:3", "openml:5", "openml:6"}
    groups = {"f1": "unseen", "f2": "train_val"}
    out = p6.family_block(fams, groups, scored, cands, sketched, seed=1)
    assert out["all"]["n_pairs"] == 4
    # found: (1,2) yes; (1,3) retrieved but not related; (2,3) related but not retrieved
    assert out["per_family"]["f1"] == {
        "group": "unseen", "n_pairs": 3, "found": 1, "retrieved": 2, "related": 2
    }  # fmt: skip
    assert out["by_group"]["unseen"]["found"]["value"] == pytest.approx(1 / 3, abs=1e-4)
    assert out["by_group"]["train_val"]["found"]["value"] == 1.0
    assert out["by_group"]["test"]["n_pairs"] == 0
    assert out["all"]["family_macro_found"] == pytest.approx((1 / 3 + 1) / 2, abs=1e-4)


def test_family_block_leaves_out_unsketched_pairs() -> None:
    scored = {("openml:5", "openml:6"): _s("openml:5", "openml:6", 0.95)}
    out = p6.family_block(_fams(), {"f1": "unseen", "f2": "unseen"}, scored, {},
                          {"openml:5", "openml:6"}, seed=1)  # fmt: skip
    assert out["unsketched_pairs"] == 3
    assert out["all"]["n_pairs"] == 1


def test_derivation_block_scores_direction_and_label() -> None:
    scored = {("openml:1", "openml:2"): _s("openml:1", "openml:2", 0.9, "B_IS_PARENT")}
    out = p6.derivation_block(_fams(), {"f1": "unseen", "f2": "unseen"}, scored,
                              {"openml:1", "openml:2"})  # fmt: skip
    assert out["n"] == 1 and out["decided"] == 1
    assert out["accuracy"] == 1.0
    assert out["label_hits"] == 1 and out["n_labelled"] == 1


def test_open_edges_skip_documented_and_excluded_pairs() -> None:
    scored = {
        ("openml:1", "openml:2"): _s("openml:1", "openml:2", 0.99),  # documented
        ("openml:8", "openml:9"): _s("openml:8", "openml:9", 0.98),  # excluded
        ("openml:1", "openml:5"): _s("openml:1", "openml:5", 0.7),
        ("openml:2", "openml:6"): _s("openml:2", "openml:6", 0.9),
        ("openml:5", "uci:3"): _s("openml:5", "uci:3", 0.1),
    }
    fams = _fams()
    block, top = p6.open_edges(scored, fams.documented_pairs(), set(scored),
                               p6.excluded_pairs(fams), n=5)  # fmt: skip
    assert block["n_candidate_pairs"] == 3
    assert block["predicted_related"] == 2
    assert block["hand_check_predicted_related"] == 2
    assert [(s.a, s.b) for s in top] == [
        ("openml:2", "openml:6"),
        ("openml:1", "openml:5"),
        ("openml:5", "uci:3"),  # below 0.5 but still in the top n of the ranking
    ]


def test_hand_check_files_round_trip(tmp_path: Path) -> None:
    top = [_s("openml:1", "openml:5", 0.7), _s("openml:2", "openml:6", 0.9)]
    names = {t: {"name": t, "n_rows": 10, "n_cols": 3, "source_url": "https://x"}
             for t in ("openml:1", "openml:2", "openml:5", "openml:6")}  # fmt: skip
    md = p6.hand_check_md(top, names, ["reason one", "reason two"])
    assert "## 1. openml:1 and openml:5" in md
    path = tmp_path / "hc.yaml"
    path.write_text(p6.hand_check_template(top), encoding="utf-8")
    verdicts = hc.load_verdicts(path)
    assert [v.related for v in verdicts] == [None, None]
    hc.check_matches_sheet(verdicts, md)
    with pytest.raises(ValueError, match="no verdict"):
        hc.precision_at_k(verdicts)


def test_precision_counts_unsure_apart(tmp_path: Path) -> None:
    edges = [
        {"a": "x:1", "b": "x:2", "related": True},  # bare yes in YAML
        {"a": "x:1", "b": "x:3", "related": "yes", "parent": "x:1"},
        {"a": "x:2", "b": "x:3", "related": "no"},
        {"a": "x:4", "b": "x:5", "related": "unsure"},
    ]
    path = tmp_path / "hc.yaml"
    path.write_text(yaml.safe_dump({"edges": edges}), encoding="utf-8")
    out = hc.precision_at_k(hc.load_verdicts(path))
    assert (out["yes"], out["no"], out["unsure"]) == (2, 1, 1)
    assert out["precision_judged"] == pytest.approx(2 / 3, abs=1e-4)
    assert out["precision_strict"] == 0.5
    lo, hi = out["precision_judged_ci95"]
    assert lo < 2 / 3 < hi
    assert out["with_parent"] == 1


def test_verdict_rejects_bad_values(tmp_path: Path) -> None:
    path = tmp_path / "hc.yaml"
    path.write_text(yaml.safe_dump({"edges": [{"a": "x:1", "b": "x:2", "related": "maybe"}]}))
    with pytest.raises(ValueError):
        hc.load_verdicts(path)
    path.write_text(yaml.safe_dump({"edges": [{"a": "x:1", "b": "x:2", "related": "yes",
                                               "parent": "x:9"}]}))  # fmt: skip
    with pytest.raises(ValueError, match="neither table"):
        hc.load_verdicts(path)


def test_wilson_interval() -> None:
    assert hc.wilson(0, 0) == (None, None)
    lo, hi = hc.wilson(30, 30)
    assert lo is not None and hi == 1.0 and 0.85 < lo < 0.9


def test_fetch_deletes_the_raw_file_even_when_reading_fails(tmp_path: Path) -> None:
    class Client:
        def download(self, url: str, dest: Path) -> tuple[int, str]:
            dest.write_text("not,a\nvalid", encoding="utf-8")
            return 1, "x"

    info = s6.TableInfo(id="uci:9", hub="uci", name="n", licence="CC BY 4.0",
                        publishable=True, source_url="u")  # fmt: skip
    with pytest.raises(Exception):  # noqa: B017 - any read failure
        s6.fetch_sketch_delete(None, info, "u", Client(), load_settings(), tmp_path)  # type: ignore[arg-type]
    assert list(tmp_path.iterdir()) == []


def test_tables_file_round_trip(tmp_path: Path) -> None:
    infos = [s6.TableInfo(id="uci:9", hub="uci", name="n", licence="CC BY 4.0",
                          publishable=True, source_url="u", status="ok", n_rows=5)]  # fmt: skip
    path = tmp_path / "t.yaml"
    s6.save_tables(infos, path)
    assert s6.load_tables(path)["uci:9"] == infos[0]


def test_score_pairs_empty() -> None:
    assert p6.score_pairs(None, {}) == {}  # type: ignore[arg-type]
    assert np.isnan(p6.read_features(Path("/nonexistent")).get(("a", "b"), [np.nan])[0])


def test_committed_hand_check_sheet_has_only_allowed_lines() -> None:
    """docs/HAND_CHECK.md holds names, counts, links, scores and aggregate evidence only."""
    import re

    md = p6.HAND_CHECK_MD.read_text(encoding="utf-8").splitlines()
    allowed = [
        r"^$",
        r"^#+ ",
        r"^[A-Za-z`*].*$",  # the fixed header paragraph (checked below)
    ]
    edge_lines = [
        r"^- \*\*(openml|uci):\d+\*\* .+: \d+ rows x \d+ columns\. Source: https://\S+$",
        r"^- Model: related (over 99%|under 1%|\d+%), most likely (PARENT_OF|SIBLING|UNRELATED), "
        r"direction (A_IS_PARENT|B_IS_PARENT|UNDETERMINED) \(A = (openml|uci):\d+\)\.$",
        r"^- Evidence: .+$",
    ]
    header_end = next(i for i, line in enumerate(md) if line.startswith("## 1."))
    for line in md[header_end:]:
        assert any(re.match(p, line) for p in allowed[:2] + edge_lines), line
    # Evidence sentences come from evidence.describe(): fixed templates around numbers.
    for line in md:
        if line.startswith("- Evidence: ") and line != "- Evidence: none listed":
            for part in line.removeprefix("- Evidence: ").split("; "):
                assert re.search(r"\d", part), part
                assert len(part) < 140, part


def test_name_reliance_bins() -> None:
    from datasetdna.features.pair_features import FEATURE_NAMES

    def row(cont: float, names: float) -> list[float]:
        x = [0.0] * len(FEATURE_NAMES)
        x[FEATURE_NAMES.index("ab_containment_wmean")] = cont
        x[FEATURE_NAMES.index("ba_containment_wmean")] = float("nan")
        x[FEATURE_NAMES.index("name_jaccard")] = names
        return x

    rows = {
        ("a:1", "a:2"): row(1.0, 0.0),
        ("a:1", "a:3"): row(0.95, 0.9),
        ("a:2", "a:3"): row(0.5, 1.0),
    }
    scored = {k: _s(k[0], k[1], p) for k, p in zip(rows, (0.2, 0.9, 0.9), strict=True)}
    out = p6.name_reliance(rows, scored, set(rows))
    assert out["names_lt_0.2"] == {"n": 1, "called_related": 0}
    assert out["names_ge_0.8"] == {"n": 1, "called_related": 1}
    assert out["names_0.2_to_0.8"] == {"n": 0, "called_related": 0}
