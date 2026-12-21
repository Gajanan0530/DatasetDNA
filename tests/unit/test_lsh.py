"""Contract tests for datasetdna/index/lsh.py (OWNER).

See docs/contracts/lsh.md. Skipped until the owner creates the module
(`make test-owner` runs them strictly).
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any

import numpy as np
import pandas as pd
import pytest

from tests.golden.generate import build_golden
from tests.lsh_helpers import col, table
from tests.owner import import_owner_module

pytestmark = pytest.mark.owner_pending
lsh = import_owner_module("datasetdna.index.lsh")
cs = import_owner_module("datasetdna.fingerprint.column_sketch")
ts = import_owner_module("datasetdna.fingerprint.table_sketch")
canon = import_owner_module("datasetdna.canonical.canonicalize")

SALT = "datasetdna-test-salt"


# --------------------------------------------------------------------------- helpers


def idf(index: Any, h: int) -> float:
    return math.log(1 + (index.n_columns + 1) / (index.document_frequency(h) + 1))


def ids(suspects: Sequence[Any]) -> list[str]:
    return [s.table_id for s in suspects]


# --------------------------------------------------------------------------- add / remove


def test_empty_index() -> None:
    index = lsh.CandidateIndex()
    assert len(index) == 0
    assert index.n_columns == 0
    assert index.query(table(col("a", [1, 2, 3]))) == []
    assert "t" not in index


def test_add_counts_tables_columns_and_document_frequency() -> None:
    index = lsh.CandidateIndex()
    index.add("t1", table(col("a", [1, 2, 3]), col("b", [3, 4])))
    index.add("t2", table(col("a", [3, 9])))
    assert len(index) == 2
    assert "t1" in index and "t2" in index
    assert index.n_columns == 3
    assert index.document_frequency(3) == 3
    assert index.document_frequency(1) == 1
    assert index.document_frequency(999) == 0


def test_duplicate_add_raises_and_changes_nothing() -> None:
    index = lsh.CandidateIndex()
    index.add("t1", table(col("a", [1, 2])))
    with pytest.raises(ValueError):
        index.add("t1", table(col("b", [5, 6])))
    assert index.n_columns == 1
    assert index.document_frequency(5) == 0


def test_remove_undoes_add_and_allows_re_adding() -> None:
    index = lsh.CandidateIndex()
    index.add("t1", table(col("a", [1, 2])))
    index.add("t2", table(col("a", [2, 3])))
    index.remove("t1")
    assert "t1" not in index
    assert len(index) == 1
    assert index.n_columns == 1
    assert index.document_frequency(1) == 0
    assert index.document_frequency(2) == 1
    assert ids(index.query(table(col("q", [1, 2])))) == ["t2"]
    index.add("t1", table(col("a", [1, 2])))
    assert ids(index.query(table(col("q", [1, 2])))) == ["t1", "t2"]


def test_remove_unknown_raises_key_error() -> None:
    with pytest.raises(KeyError):
        lsh.CandidateIndex().remove("nope")


def test_sensitive_and_empty_columns_are_not_indexed() -> None:
    index = lsh.CandidateIndex()
    index.add("t1", table(col("flag", [1, 2], sensitive=True), col("empty", [])))
    assert len(index) == 1
    assert "t1" in index
    assert index.n_columns == 0
    assert index.document_frequency(1) == 0
    assert index.query(table(col("q", [1, 2]))) == []


def test_minhash_columns_are_rejected_in_add() -> None:
    index = lsh.CandidateIndex()
    bad = table(col("a", [1, 2]), col("m", [3, 4], method=cs.SketchMethod.MINHASH))
    with pytest.raises(ValueError):
        index.add("t1", bad)
    assert len(index) == 0
    assert index.n_columns == 0


def test_minhash_check_covers_sensitive_columns_too() -> None:
    bad = table(col("m", [3, 4], sensitive=True, method=cs.SketchMethod.MINHASH))
    with pytest.raises(ValueError):
        lsh.CandidateIndex().add("t1", bad)


def test_minhash_query_column_is_rejected() -> None:
    index = lsh.CandidateIndex()
    index.add("t1", table(col("a", [1, 2])))
    with pytest.raises(ValueError):
        index.query(table(col("m", [1, 2], method=cs.SketchMethod.MINHASH)))


def test_same_column_name_in_two_tables_is_two_columns() -> None:
    index = lsh.CandidateIndex()
    index.add("t1", table(col("age", [1, 2])))
    index.add("t2", table(col("age", [1, 2])))
    assert index.n_columns == 2
    assert index.document_frequency(1) == 2


# --------------------------------------------------------------------------- scoring


def test_column_score_matches_the_formula() -> None:
    index = lsh.CandidateIndex()
    index.add("t1", table(col("a", [1, 2, 3, 4])))
    index.add("t2", table(col("a", [1, 50, 60])))
    index.add("t3", table(col("a", [70, 80])))
    q = table(col("q", [1, 2, 99]))
    got = {s.table_id: s for s in index.query(q)}
    w = {h: idf(index, h) for h in (1, 2, 99)}
    total = w[1] + w[2] + w[99]
    assert got["t1"].score == pytest.approx((w[1] + w[2]) / total, abs=1e-12)
    assert got["t2"].score == pytest.approx(w[1] / total, abs=1e-12)
    assert "t3" not in got
    assert got["t1"].n_columns_hit == 1


def test_rare_hashes_weigh_more_than_common_ones() -> None:
    index = lsh.CandidateIndex()
    # hash 1 is everywhere, hash 2 is rare
    for i in range(10):
        index.add(f"common{i}", table(col("a", [1, 100 + i])))
    index.add("rare", table(col("a", [2, 500])))
    index.add("both_common", table(col("a", [1, 600])))
    got = index.query(table(col("q", [1, 2])))
    assert got[0].table_id == "rare"


def test_table_score_sums_best_column_per_query_column() -> None:
    index = lsh.CandidateIndex()
    index.add("t1", table(col("x", [1, 2]), col("y", [1, 2, 3, 4]), col("z", [10, 11])))
    q = table(col("qa", [1, 2]), col("qb", [10, 11]), col("qc", [77]))
    (s,) = index.query(q)
    # qa: best 1.0 (column x); qb: 1.0 (column z); qc: no hit
    assert s.score == pytest.approx(2.0, abs=1e-12)
    assert s.n_columns_hit == 2


def test_one_indexed_column_can_serve_several_query_columns() -> None:
    index = lsh.CandidateIndex()
    index.add("t1", table(col("x", [1, 2, 3])))
    (s,) = index.query(table(col("qa", [1, 2]), col("qb", [2, 3])))
    assert s.score == pytest.approx(2.0, abs=1e-12)
    assert s.n_columns_hit == 2


def test_exact_copy_column_gives_best_one() -> None:
    index = lsh.CandidateIndex()
    index.add("t1", table(col("x", [5, 6, 7])))
    index.add("t2", table(col("x", [5, 6, 7, 8, 9])))
    got = {s.table_id: s.score for s in index.query(table(col("q", [5, 6, 7])))}
    assert got["t1"] == pytest.approx(1.0, abs=1e-12)
    assert got["t2"] == pytest.approx(1.0, abs=1e-12)


def test_ranking_is_by_score_then_table_id() -> None:
    index = lsh.CandidateIndex()
    for tid in ("b", "a", "c"):
        index.add(tid, table(col("x", [1, 2])))
    index.add("best", table(col("x", [1, 2]), col("y", [3, 4])))
    got = index.query(table(col("q1", [1, 2]), col("q2", [3, 4])))
    assert ids(got) == ["best", "a", "b", "c"]
    assert got[0].score > got[1].score


def test_limit_and_exclude() -> None:
    index = lsh.CandidateIndex()
    for i in range(5):
        index.add(f"t{i}", table(col("x", [1, 2 + i])))
    q = table(col("q", [1]))
    assert len(index.query(q, limit=3)) == 3
    assert len(index.query(q, limit=50)) == 5
    got = index.query(q, limit=50, exclude={"t0", "t3", "unknown"})
    assert ids(got) == ["t1", "t2", "t4"]


def test_limit_below_one_raises() -> None:
    index = lsh.CandidateIndex()
    with pytest.raises(ValueError):
        index.query(table(col("q", [1])), limit=0)


def test_query_with_no_indexable_column_returns_nothing() -> None:
    index = lsh.CandidateIndex()
    index.add("t1", table(col("x", [1, 2])))
    assert index.query(table(col("q", [1, 2], sensitive=True))) == []
    assert index.query(table()) == []


def test_query_does_not_change_the_index() -> None:
    index = lsh.CandidateIndex()
    index.add("t1", table(col("x", [1, 2])))
    before = (len(index), index.n_columns, index.document_frequency(1))
    index.query(table(col("q", [1, 2, 3])))
    assert (len(index), index.n_columns, index.document_frequency(1)) == before
    assert index.document_frequency(3) == 0


def test_indexed_query_table_is_returned_unless_excluded() -> None:
    index = lsh.CandidateIndex()
    sk = table(col("x", [1, 2]), col("y", [3, 4]))
    index.add("me", sk)
    index.add("other", table(col("x", [1, 2])))
    got = index.query(sk)
    assert ids(got) == ["me", "other"]
    assert got[0].score == pytest.approx(2.0, abs=1e-12)
    assert ids(index.query(sk, exclude={"me"})) == ["other"]


def test_suspect_fields() -> None:
    index = lsh.CandidateIndex()
    index.add("t1", table(col("x", [1, 2])))
    (s,) = index.query(table(col("q", [1])))
    assert isinstance(s, lsh.Suspect)
    assert isinstance(s.table_id, str)
    assert isinstance(s.score, float)
    assert isinstance(s.n_columns_hit, int)
    with pytest.raises(AttributeError):
        s.score = 2.0


# --------------------------------------------------------------------------- golden example


@pytest.fixture(scope="module")
def golden_index() -> tuple[Any, dict[str, Any]]:
    g = build_golden()
    sketches = {
        name: ts.sketch_table(canon.canonicalize(df), salt=SALT, settings=ts.D3)
        for name, df in g.tables.items()
    }
    index = lsh.CandidateIndex()
    for name, sk in sketches.items():
        index.add(name, sk)
    return index, sketches


def test_golden_children_find_their_parent(golden_index: tuple[Any, dict[str, Any]]) -> None:
    index, sketches = golden_index
    for child in ("B", "D"):
        got = ids(index.query(sketches[child], limit=2, exclude={child}))
        assert "A" in got, f"{child} should list A among its top 2 suspects, got {got}"


def test_golden_unrelated_table_finds_nothing_strong(
    golden_index: tuple[Any, dict[str, Any]],
) -> None:
    index, sketches = golden_index
    got = index.query(sketches["E"], exclude={"E"})
    assert all(s.score < 0.5 for s in got)


def test_real_sketches_round_trip_through_the_index() -> None:
    rng = np.random.default_rng(3)
    df = pd.DataFrame({"v": rng.normal(size=500).round(4), "w": rng.integers(0, 10**6, 500)})
    sk = ts.sketch_table(canon.canonicalize(df), salt=SALT, settings=ts.D3)
    index = lsh.CandidateIndex()
    index.add("t", sk)
    (s,) = index.query(sk)
    n_indexable = sum(1 for c in sk.columns if not c.sensitive and c.exact.values)
    assert s.score == pytest.approx(float(n_indexable), abs=1e-9)
