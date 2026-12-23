"""Tests for benchmark/real_families.py and the committed real_families.yaml."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
import yaml
from pydantic import ValidationError

from benchmark import real_families as rf


def _write(tmp_path: Path, body: dict[str, Any]) -> Path:
    path = tmp_path / "fams.yaml"
    path.write_text(yaml.safe_dump(body), encoding="utf-8")
    return path


def _fam(fid: str, members: list[str], **kw: Any) -> dict[str, Any]:
    return {"id": fid, "evidence": ["same_name"], "members": members, **kw}


def test_committed_file_loads_and_checks() -> None:
    fams = rf.load_families()
    assert len(fams.families) >= 15
    assert len(fams.members()) == len(set(fams.members()))
    for f in fams.families:
        for d in f.derivations:
            assert "description" in d.source or "issue" in d.source or "UCI" in d.source


def test_committed_file_has_every_issue167_registry_member() -> None:
    """The issue-167 tables already in the benchmark registry are all in the list."""
    members = set(rf.load_families().members())
    for m in ("openml:31", "openml:37", "openml:23", "openml:40981", "openml:15",
              "openml:40975", "openml:3", "openml:182", "openml:1510"):  # fmt: skip
        assert m in members


def test_pairs_are_sorted_and_complete() -> None:
    f = rf.Family.model_validate(_fam("x", ["uci:3", "openml:2", "openml:10"]))
    assert f.pairs() == [
        ("openml:10", "openml:2"),
        ("openml:10", "uci:3"),
        ("openml:2", "uci:3"),
    ]


@pytest.mark.parametrize(
    ("body", "message"),
    [
        ({"families": [_fam("a", ["openml:1", "openml:2"]), _fam("b", ["openml:2", "uci:5"])]},
         "two families"),
        ({"families": [_fam("a", ["openml:1", "openml:2"]), _fam("a", ["openml:3", "uci:5"])]},
         "share an id"),
        ({"families": [_fam("a", ["openml:1", "openml:2"],
                            derivations=[{"parent": "openml:1", "child": "openml:9",
                                          "label": None, "source": "OpenML description x"}])]},
         "not a member"),
        ({"families": [_fam("a", ["openml:1", "openml:2"])],
          "excluded": [{"members": ["openml:2"], "reason": "a reason long enough"}]},
         "also family members"),
    ],
)  # fmt: skip
def test_check_rejects_ambiguous_truth(tmp_path: Path, body: dict[str, Any], message: str) -> None:
    with pytest.raises(ValueError, match=message):
        rf.load_families(_write(tmp_path, {"version": 1, **body}))


@pytest.mark.parametrize(
    "family",
    [
        _fam("a", ["openml:1"]),  # one member
        _fam("a", ["openml:1", "kaggle:2"]),  # unknown hub
        _fam("a", ["openml:1", "openml:1"]),  # listed twice
        {"id": "a", "evidence": ["rumour"], "members": ["openml:1", "openml:2"]},
        _fam("a", ["openml:1", "openml:2"],
             derivations=[{"parent": "openml:1", "child": "openml:2", "label": "BIGGER",
                           "source": "OpenML description x"}]),
    ],
)  # fmt: skip
def test_schema_rejects_bad_entries(family: dict[str, Any]) -> None:
    with pytest.raises(ValidationError):
        rf.RealFamilies.model_validate({"version": 1, "families": [family]})


def test_leakage_group() -> None:
    split = {"openml:1": "train", "openml:2": "val", "openml:3": "test"}
    assert rf.leakage_group(["openml:1", "uci:4"], split) == "train_val"
    assert rf.leakage_group(["openml:2", "openml:3"], split) == "train_val"
    assert rf.leakage_group(["openml:3", "uci:4"], split) == "test"
    assert rf.leakage_group(["openml:9", "uci:4"], split) == "unseen"


def test_committed_groups_match_the_benchmark_split() -> None:
    fams = {f.id: f for f in rf.load_families().families}
    split = rf.load_base_split()
    assert rf.leakage_group(fams["credit_g"].members, split) == "train_val"
    assert rf.leakage_group(fams["wine_quality"].members, split) == "test"
    assert rf.leakage_group(fams["glass"].members, split) == "unseen"


def test_registry_bases_sharing_a_source_page_are_listed() -> None:
    """A benchmark base whose source page matches a family member's is in that family
    (or is explicitly excluded). This caught four missed members on 2026-12-23."""
    from benchmark.base_tables import is_specific_source_url, load_registry, normalize_url

    fams = rf.load_families()
    family_of = fams.family_of()
    excluded = {m for ex in fams.excluded for m in ex.members}
    url_family: dict[str, str] = {}
    tables = load_registry().tables
    for t in tables:
        u = normalize_url(t.original_data_url)
        if u and is_specific_source_url(u) and t.id in family_of:
            url_family.setdefault(u, family_of[t.id])
    missing = [
        (t.id, url_family[u])
        for t in tables
        if (u := normalize_url(t.original_data_url)) in url_family
        and t.id not in family_of
        and t.id not in excluded
    ]
    assert missing == []
