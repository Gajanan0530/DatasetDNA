"""Golden example, Phase 3: candidate search and column alignment (spec: <golden_example>).

Runs the owner's index, transform detectors and matcher on the golden tables at the
chosen fingerprint settings (D-031: D3 at 32 KiB). Later phases decide the final
edges; here we check what Phase 3 promises:
- the true parent A is among the top suspects of B and of D;
- B and D align with A column by column, with the right rounding steps;
- the false friend C has no value evidence on its one high-cardinality column;
- the unrelated table E scores far below a real child;
- hiding the column names changes none of this.
"""

from __future__ import annotations

from typing import Any

import pandas as pd
import pytest

from tests.golden.generate import build_golden
from tests.owner import import_owner_module

canon = import_owner_module("datasetdna.canonical.canonicalize")
ts = import_owner_module("datasetdna.fingerprint.table_sketch")
lsh = import_owner_module("datasetdna.index.lsh")
tr = import_owner_module("datasetdna.align.transforms")
cm = import_owner_module("datasetdna.align.column_matcher")
settings_mod = import_owner_module("datasetdna.fingerprint.settings")

SALT = "datasetdna-golden-salt"
VALUE_EVIDENCE = {"exact", "rounded", "binned"}


def _sketch(df: pd.DataFrame) -> Any:
    return ts.sketch_table(
        canon.canonicalize(df), salt=SALT, settings=settings_mod.chosen_settings()
    )


@pytest.fixture(scope="module")
def golden() -> Any:
    return build_golden()


@pytest.fixture(scope="module")
def sketches(golden: Any) -> dict[str, Any]:
    return {name: _sketch(df) for name, df in golden.tables.items()}


@pytest.fixture(scope="module")
def index(sketches: dict[str, Any]) -> Any:
    idx = lsh.CandidateIndex()
    for name, sk in sketches.items():
        idx.add(name, sk)
    return idx


def _suspects(index: Any, sketch: Any, me: str, limit: int = 25) -> list[Any]:
    return list(index.query(sketch, limit=limit, exclude=[me]))


def _pairs(al: Any) -> dict[str, tuple[str, str, float | None]]:
    return {p.child: (p.parent, str(p.transform.kind), p.transform.step) for p in al.pairs}


@pytest.mark.parametrize("child", ["B", "D"])
def test_parent_a_is_a_top_suspect(index: Any, sketches: dict[str, Any], child: str) -> None:
    top = [s.table_id for s in _suspects(index, sketches[child], child, limit=2)]
    assert "A" in top


def test_b_aligns_with_a(sketches: dict[str, Any]) -> None:
    al = cm.match_columns(sketches["B"], sketches["A"])
    assert _pairs(al) == {
        "age": ("age", "exact", None),
        "bought": ("bought", "exact", None),
        "income": ("income", "rounded", 1000.0),
    }
    assert al.dropped == ("city",)
    assert al.new == ()  # row_id is an ID column: the canonicalizer drops it before sketching


def test_d_aligns_with_a(sketches: dict[str, Any]) -> None:
    al = cm.match_columns(sketches["D"], sketches["A"])
    assert _pairs(al) == {
        "age": ("age", "exact", None),
        "bought": ("bought", "exact", None),
        "city": ("city", "exact", None),
        "income": ("income", "rounded", 500.0),
    }
    assert al.new == () and al.dropped == ()


def test_false_friend_has_no_value_evidence_on_income(sketches: dict[str, Any]) -> None:
    # C shares A's names and the small domains of age, city and bought, so those
    # columns match exactly. Only income can tell them apart, and it shows no
    # value evidence: at most a shape fit. Rejecting C is Phase 4's job.
    al = cm.match_columns(sketches["C"], sketches["A"])
    income = {p.child: p for p in al.pairs}.get("income")
    assert income is None or str(income.transform.kind) not in VALUE_EVIDENCE
    res = tr.detect_transform(sketches["C"].column("income"), sketches["A"].column("income"))
    assert res.scores[tr.TransformKind.EXACT] < 0.1
    assert res.scores[tr.TransformKind.ROUNDED] < 0.1


def test_unrelated_e_scores_far_below_real_children(index: Any, sketches: dict[str, Any]) -> None:
    def score_of_a(child: str) -> float:
        found = {s.table_id: s.score for s in _suspects(index, sketches[child], child)}
        return float(found.get("A", 0.0))

    assert score_of_a("E") < 0.5
    assert score_of_a("B") >= 2 * score_of_a("E")
    assert score_of_a("D") >= 2 * score_of_a("E")


def test_hidden_names_change_nothing(golden: Any, sketches: dict[str, Any], index: Any) -> None:
    b = golden.tables["B"]
    hidden_names = {c: f"x{i}" for i, c in enumerate(b.columns)}
    hidden = _sketch(b.rename(columns=hidden_names))
    top = [s.table_id for s in _suspects(index, hidden, "B", limit=2)]
    assert "A" in top
    al = cm.match_columns(hidden, sketches["A"])
    back = {v: k for k, v in hidden_names.items()}
    assert {back[c]: v for c, v in _pairs(al).items()} == {
        "age": ("age", "exact", None),
        "bought": ("bought", "exact", None),
        "income": ("income", "rounded", 1000.0),
    }
    assert al.dropped == ("city",)
    # Without its telling name, row_id is no longer recognised as an ID; it is kept
    # and correctly reported as a new column.
    assert [back[c] for c in al.new] == ["row_id"]
