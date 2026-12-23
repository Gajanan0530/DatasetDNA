"""Tests for the UCI registry's no-overlap rule (D-057). No network."""

from __future__ import annotations

from benchmark import build_uci_registry as bu


def test_norm() -> None:
    assert bu.norm("Statlog (German Credit Data)") == "statloggermancreditdata"
    assert bu.norm("statlog+(german+credit+data)") == "statloggermancreditdata"


def test_openml_side_keys_reads_old_and_new_uci_links() -> None:
    keys, ids = bu.openml_side_keys(
        [
            "https://archive.ics.uci.edu/ml/datasets/statlog+(german+credit+data)",
            "https://archive.ics.uci.edu/dataset/42/glass+identification",
            "https://example.org/other",
            None,
        ],
        ["credit-g", "Abalone"],
    )
    assert "statloggermancreditdata" in keys
    assert {"creditg", "abalone"} <= keys
    assert ids == {42}


def test_overlap_reason_blocks_every_kind_of_overlap() -> None:
    keys, ids = bu.openml_side_keys(
        ["https://archive.ics.uci.edu/ml/datasets/statlog+(german+credit+data)",
         "https://archive.ics.uci.edu/dataset/42/glass+identification"],
        ["abalone"],
    )  # fmt: skip
    members = {"uci:105"}
    assert bu.overlap_reason(105, "Congressional Voting", "", keys, ids, members)
    assert bu.overlap_reason(42, "Glass Identification", "", keys, ids, members)
    assert bu.overlap_reason(144, "Statlog (German Credit Data)", "", keys, ids, members)
    assert bu.overlap_reason(1, "Abalone", "abalone", keys, ids, members)
    assert bu.overlap_reason(7, "Something", "statlog+german+credit+data", keys, ids, members)
    assert bu.overlap_reason(9, "Auto MPG", "auto+mpg", keys, ids, members) is None


def test_real_family_uci_members_are_all_blocked() -> None:
    """Every UCI table in the real-family list is refused as a cross-hub training base."""
    from benchmark import real_families as rf

    members = set(rf.load_families().members())
    for m in members:
        if m.startswith("uci:"):
            uid = int(m.split(":")[1])
            assert bu.overlap_reason(uid, "x", "", set(), set(), members)


def test_containment_and_manual_overlaps() -> None:
    keys, ids = bu.openml_side_keys([], ["steel-plates-fault", "Diabetes130US", "segment"])
    assert bu.overlap_reason(198, "Steel Plates Faults", "", keys, ids, set())
    assert bu.overlap_reason(296, "Diabetes 130-US Hospitals", "", keys, ids, set())
    assert bu.overlap_reason(81, "Pen-Based Recognition", "", keys, ids, set())
    # short names ("segment") are not matched by containment
    assert bu.overlap_reason(229, "Skin Segmentation", "", keys, ids, set()) is None


def test_committed_uci_registry_has_no_overlap() -> None:
    """No table in benchmark/uci_tables.yaml overlaps the OpenML side (committed files only)."""
    from pathlib import Path

    from benchmark import real_families as rf
    from benchmark.base_tables import load_registry
    from eval import phase6_sketch as s6

    reg = load_registry().tables
    names = [t.name for t in reg] + [i.name for i in s6.load_tables().values() if i.name]
    keys, ids = bu.openml_side_keys([t.original_data_url for t in reg], names)
    members = set(rf.load_families().members())
    uci_tables = load_registry(Path(bu.UCI_REGISTRY_PATH)).tables
    assert len(uci_tables) >= 100
    bad = [t.id for t in uci_tables if bu.overlap_reason(t.hub_id, t.name, "", keys, ids, members)]
    assert bad == []
