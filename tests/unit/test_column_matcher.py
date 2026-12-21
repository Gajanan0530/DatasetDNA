"""Contract tests for datasetdna/align/column_matcher.py (OWNER).

See docs/contracts/column_matcher.md. Skipped until the owner creates the module
(`make test-owner` runs them strictly).
"""

from __future__ import annotations

import dataclasses
from typing import Any

import numpy as np
import pandas as pd
import pytest

from tests.lsh_helpers import table
from tests.owner import import_owner_module
from tests.transform_helpers import BASE_Q, cat, num, vs

pytestmark = pytest.mark.owner_pending
cm = import_owner_module("datasetdna.align.column_matcher")
tr = import_owner_module("datasetdna.align.transforms")
cs = import_owner_module("datasetdna.fingerprint.column_sketch")
ts = import_owner_module("datasetdna.fingerprint.table_sketch")
canon = import_owner_module("datasetdna.canonical.canonicalize")
mut = import_owner_module("benchmark.mutations")

SALT = "datasetdna-test-salt"


def plain(name: str, hashes: list[int]) -> Any:
    """A numeric column with no quantiles and no decimals: only exact containment can score."""
    return num(hashes, name=name, quantiles=None, decimals=None)


def block(start: int, n: int = 20) -> list[int]:
    return list(range(start, start + n))


def pairs_of(al: Any) -> dict[str, str]:
    return {p.child: p.parent for p in al.pairs}


def scaled_q(a: float, b: float) -> tuple[float, ...]:
    return tuple(a * q + b for q in BASE_Q)


# --------------------------------------------------------------------------- constants and types


def test_constants() -> None:
    kinds = tr.TransformKind
    assert cm.MATCH_FLOOR == 0.5
    assert dict(cm.EVIDENCE_WEIGHT) == {
        kinds.EXACT: 1.0,
        kinds.ROUNDED: 1.0,
        kinds.BINNED: 1.0,
        kinds.RECODED: 0.8,
        kinds.SCALED: 0.8,
    }


def test_types_are_frozen() -> None:
    al = cm.match_columns(table(plain("a", block(100))), table(plain("a", block(100))))
    with pytest.raises(AttributeError):
        al.pairs = ()
    with pytest.raises(AttributeError):
        al.pairs[0].score = 0.0


# --------------------------------------------------------------------------- pair_score


def test_pair_score_exact() -> None:
    score, res = cm.pair_score(plain("a", block(100)), plain("b", block(100)))
    assert score == 1.0
    assert res.kind == tr.TransformKind.EXACT


def test_pair_score_scaled_is_weighted() -> None:
    child = num(block(500), decimals=3, quantiles=scaled_q(2.54, 3.0))
    parent = num(block(100), decimals=3)
    score, res = cm.pair_score(child, parent)
    assert res.kind == tr.TransformKind.SCALED
    assert score == pytest.approx(0.8 * res.score)


def test_pair_score_recoded_is_weighted() -> None:
    score, res = cm.pair_score(cat([21, 22, 23, 24]), cat([11, 12, 13, 14]))
    assert res.kind == tr.TransformKind.RECODED
    assert score == pytest.approx(0.8)


def test_pair_score_unknown_is_zero() -> None:
    score, res = cm.pair_score(plain("a", block(100)), plain("b", block(900)))
    assert res.kind == tr.TransformKind.UNKNOWN
    assert score == 0.0


def test_pair_score_returns_the_loop6_result() -> None:
    child = num(block(500), decimals=3, quantiles=scaled_q(2.0, 1.0))
    parent = num(block(100), decimals=3)
    _, res = cm.pair_score(child, parent)
    assert res == tr.detect_transform(child, parent)


# --------------------------------------------------------------------------- match_columns basics


def test_self_match() -> None:
    t = table(plain("a", block(100)), plain("b", block(200)), plain("c", block(300)))
    al = cm.match_columns(t, t)
    assert pairs_of(al) == {"a": "a", "b": "b", "c": "c"}
    assert all(p.score == 1.0 and p.transform.kind == "exact" for p in al.pairs)
    assert al.new == () and al.dropped == ()


def test_dropped_and_new() -> None:
    child = table(plain("a", block(100)), plain("n", block(900)))
    parent = table(plain("a", block(100)), plain("d", block(200)))
    al = cm.match_columns(child, parent)
    assert pairs_of(al) == {"a": "a"}
    assert al.new == ("n",)
    assert al.dropped == ("d",)


def test_names_are_ignored() -> None:
    # The child's names are swapped on purpose: matching must follow the values.
    child = table(plain("price", block(200)), plain("age", block(100)))
    parent = table(plain("age", block(200)), plain("price", block(100)))
    assert pairs_of(cm.match_columns(child, parent)) == {"price": "age", "age": "price"}


def test_global_best_beats_greedy() -> None:
    a, b = block(100), block(200, 10)
    x = a[:18] + b[:8]  # A-X 0.9, B-X 0.8
    y = a[:17] + b[:1]  # A-Y 0.85, B-Y 0.1 (below the floor)
    al = cm.match_columns(table(plain("A", a), plain("B", b)), table(plain("X", x), plain("Y", y)))
    assert pairs_of(al) == {"A": "Y", "B": "X"}
    assert sum(p.score for p in al.pairs) == pytest.approx(1.65)


def test_weak_pair_cannot_push_out_strong_one() -> None:
    a, b = block(100), block(200, 10)
    x = a[:18] + b[:6]  # A-X 0.9, B-X 0.6
    y = a[:8]  # A-Y 0.4 (below the floor)
    al = cm.match_columns(table(plain("A", a), plain("B", b)), table(plain("X", x), plain("Y", y)))
    # Unfloored, A-Y + B-X (1.0) would beat A-X (0.9), and then A-Y would be cut.
    assert pairs_of(al) == {"A": "X"}
    assert al.new == ("B",)
    assert al.dropped == ("Y",)


def test_value_evidence_beats_shape_lookalike() -> None:
    child_hashes = block(100)
    child = num(child_hashes, name="c", decimals=3, quantiles=scaled_q(2.0, 0.0))
    p_values = num(child_hashes[:17] + block(700, 3), name="p1", decimals=3, quantiles=None)
    p_shape = num(block(400, 40), name="p2", decimals=3)  # SCALED 1.0 -> weighted 0.8
    al = cm.match_columns(table(child), table(p_values, p_shape))
    assert pairs_of(al) == {"c": "p1"}
    assert al.pairs[0].score == pytest.approx(0.85)
    assert al.dropped == ("p2",)


def test_floor_parameter() -> None:
    child = table(plain("a", block(100)))
    parent = table(plain("p", block(100, 17) + block(900, 3)))  # 0.85
    assert pairs_of(cm.match_columns(child, parent, floor=0.85)) == {"a": "p"}
    al = cm.match_columns(child, parent, floor=0.86)
    assert al.pairs == () and al.new == ("a",) and al.dropped == ("p",)


@pytest.mark.parametrize("floor", [0.0, -0.5, 1.001, 3.0])
def test_bad_floor_raises(floor: float) -> None:
    t = table(plain("a", block(100)))
    with pytest.raises(ValueError):
        cm.match_columns(t, t, floor=floor)


def test_duplicate_names_raise() -> None:
    dup = table(plain("a", block(100)), plain("a", block(200)))
    ok = table(plain("a", block(100)))
    with pytest.raises(ValueError):
        cm.match_columns(dup, ok)
    with pytest.raises(ValueError):
        cm.match_columns(ok, dup)


def test_empty_tables() -> None:
    full = table(plain("b", block(100)), plain("a", block(200)))
    empty = table()
    al = cm.match_columns(empty, full)
    assert al.pairs == () and al.new == () and al.dropped == ("a", "b")
    al = cm.match_columns(full, empty)
    assert al.pairs == () and al.new == ("a", "b") and al.dropped == ()
    al = cm.match_columns(empty, empty)
    assert al == cm.Alignment(pairs=(), new=(), dropped=())


def test_method_mismatch_raises() -> None:
    minhash = cs.ValueSketch(
        method=cs.SketchMethod.MINHASH, k=16, n_distinct=3, values=tuple(range(16))
    )
    child = table(num(name="a", exact=minhash, quantiles=None))
    with pytest.raises(ValueError):
        cm.match_columns(child, table(plain("a", block(100))))


def test_output_is_sorted() -> None:
    child = table(
        plain("z", block(100)),
        plain("m", block(200)),
        plain("q", block(800)),
        plain("b", block(900)),
    )
    parent = table(
        plain("y", block(200)),
        plain("c", block(100)),
        plain("w", block(300)),
        plain("d", block(400)),
    )
    al = cm.match_columns(child, parent)
    assert [p.child for p in al.pairs] == ["m", "z"]
    assert al.new == ("b", "q")
    assert al.dropped == ("d", "w")


def test_column_order_does_not_matter() -> None:
    cols_c = [plain("a", block(100)), plain("b", block(200)), cat(block(300, 4), name="c")]
    cols_p = [plain("x", block(200)), cat(block(600, 4), name="y"), plain("z", block(100))]
    base = cm.match_columns(table(*cols_c), table(*cols_p))
    assert cm.match_columns(table(*reversed(cols_c)), table(*reversed(cols_p))) == base
    assert cm.match_columns(table(*cols_c[1:], cols_c[0]), table(*cols_p)) == base


def test_identical_sketches_tie_broken_by_name() -> None:
    def twin(name: str) -> Any:
        return plain(name, block(100))

    # The two input orders differ on purpose: without the canonical sort the pairing
    # would follow input order (b-x, a-y), not the names.
    al = cm.match_columns(table(twin("b"), twin("a")), table(twin("x"), twin("y")))
    assert pairs_of(al) == {"a": "x", "b": "y"}


def test_inputs_unchanged() -> None:
    child = table(plain("a", block(100)), plain("b", block(200)))
    parent = table(plain("x", block(200)), plain("y", block(100)))
    before = (dataclasses.replace(child), dataclasses.replace(parent))
    cm.match_columns(child, parent)
    assert (child, parent) == before
    assert [c.name for c in child.columns] == ["a", "b"]


def test_pair_scores_match_pair_score() -> None:
    child = table(
        num(block(500), name="s", decimals=3, quantiles=scaled_q(3.0, 1.0)),
        cat([21, 22, 23], name="r"),
    )
    parent = table(num(block(100), name="p", decimals=3), cat([11, 12, 13], name="q"))
    al = cm.match_columns(child, parent)
    cols_c = {c.name: c for c in child.columns}
    cols_p = {c.name: c for c in parent.columns}
    assert pairs_of(al) == {"s": "p", "r": "q"}
    for p in al.pairs:
        score, res = cm.pair_score(cols_c[p.child], cols_p[p.parent])
        assert p.score == score
        assert p.transform == res


def test_level_hashes_do_not_confuse_matching() -> None:
    # A rounded child matches through the parent's levels, not its exact values.
    rounded_child = num(block(7000), name="r", decimals=0)
    parent_x = num(block(100), name="x", decimals=3, rounded=[(10.0, vs(block(7000)))])
    parent_z = num(block(300), name="z", decimals=3, quantiles=None)
    al = cm.match_columns(table(rounded_child), table(parent_x, parent_z))
    assert pairs_of(al) == {"r": "x"}
    assert al.pairs[0].transform.kind == "rounded"
    assert al.pairs[0].transform.step == 10.0


# --------------------------------------------------------------------------- end to end
# Real mutations, canonicalized and sketched by the owner's earlier modules.


def _sketch(df: pd.DataFrame) -> Any:
    return ts.sketch_table(canon.canonicalize(df), salt=SALT, settings=ts.D3)


@pytest.fixture(scope="module")
def parent_df() -> pd.DataFrame:
    rng = np.random.default_rng(11)
    n = 3000
    return pd.DataFrame(
        {
            "x": rng.normal(50, 10, n).round(3),
            "c": rng.choice(["alpha", "beta", "gamma", "delta"], n),
            "i": rng.integers(0, 1000, n),
            "z": rng.exponential(5.0, n).round(4),
        }
    )


def test_e2e_identity(parent_df: pd.DataFrame) -> None:
    sk = _sketch(parent_df)
    al = cm.match_columns(_sketch(parent_df.copy()), sk)
    assert pairs_of(al) == {"x": "x", "c": "c", "i": "i", "z": "z"}
    assert all(p.transform.kind == "exact" for p in al.pairs)


def test_e2e_mixed_mutations_with_misleading_names(parent_df: pd.DataFrame) -> None:
    rng = np.random.default_rng(3)
    df = mut.scale_numeric(parent_df, rng, column="x", factor=2.54, offset=3.0).child
    df = mut.recode_categories(df, rng, column="c").child
    df = mut.drop_columns(df, rng, columns=["i"]).child
    df = df.rename(columns={"x": "c", "c": "z", "z": "x"})  # names now lie
    df["w"] = [f"note-{k}" for k in range(len(df))]  # a new text column
    al = cm.match_columns(_sketch(df), _sketch(parent_df))
    assert pairs_of(al) == {"c": "x", "z": "c", "x": "z"}
    kinds = {p.child: p.transform.kind for p in al.pairs}
    assert kinds == {"c": "scaled", "z": "recoded", "x": "exact"}
    assert al.new == ("w",)
    assert al.dropped == ("i",)
