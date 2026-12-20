"""Contract tests for datasetdna/fingerprint/column_sketch.py (OWNER).

See docs/contracts/column_sketch.md. Skipped until the owner creates the module
(`make test-owner` runs them strictly).
"""

from __future__ import annotations

import dataclasses

import numpy as np
import pandas as pd
import pytest

from tests.golden.generate import build_golden
from tests.owner import import_owner_module

pytestmark = pytest.mark.owner_pending
cs = import_owner_module("datasetdna.fingerprint.column_sketch")
h = import_owner_module("datasetdna.fingerprint.hashing")
ct = import_owner_module("datasetdna.canonical.types")
canon = import_owner_module("datasetdna.canonical.canonicalize")

SALT = "datasetdna-test-salt"
U64 = np.uint64
MINHASH = cs.SketchMethod.MINHASH
BOTTOMK = cs.SketchMethod.BOTTOMK
METHODS = [MINHASH, BOTTOMK]

# Frozen known answers, computed once with plain Python ints (contract section 3).
MIX64_KNOWN = [
    (0, 16294208416658607535),
    (1, 10451216379200822465),
    (2, 10905525725756348110),
    (12345, 2454886589211414944),
    (2**64 - 1, 16490336266968443936),
]
MINHASH_KNOWN = [
    (
        [1, 2, 3],
        (627405149472732430, 9716232063330790915, 10842689389309339473, 2554043094958247610),
    ),
    (
        [10**18, 7],
        (1003420691712130019, 8539534861681033356, 1988111358474182198, 10584862655508060358),
    ),
]


def arr(values: list[int]) -> np.ndarray:
    return np.array(values, dtype=np.uint64)


def hashes_of(n_from: int, n_to: int) -> np.ndarray:
    """Salted hashes of the integers n_from .. n_to - 1: realistic, well spread inputs."""
    out: np.ndarray = h.hash_column(pd.Series(np.arange(n_from, n_to), dtype="Int64"), SALT)
    return out


def info_for(df: pd.DataFrame, column: str):  # type: ignore[no-untyped-def]
    table = canon.canonicalize(df)
    info = next(c for c in table.columns if c.name == column)
    return table.data[column], info


# ----------------------------------------------------------------------------- constants


def test_constants() -> None:
    assert cs.DEFAULT_K == 128
    assert cs.EMPTY_SLOT == 2**64 - 1
    assert tuple(i / 20 for i in range(1, 20)) == cs.QUANTILE_POINTS
    assert len(cs.QUANTILE_POINTS) == 19
    assert cs.N_PATTERNS == 8
    assert cs.COLUMN_OVERHEAD_BYTES == 64
    assert cs.VALUE_SKETCH_OVERHEAD_BYTES == 16
    assert cs.SketchMethod.MINHASH == "minhash"
    assert cs.SketchMethod.BOTTOMK == "bottomk"


# ----------------------------------------------------------------------------- mix64


def test_mix64_known_answers() -> None:
    xs = arr([x for x, _ in MIX64_KNOWN])
    out = cs.mix64(xs)
    assert isinstance(out, np.ndarray) and out.dtype == np.uint64 and out.shape == xs.shape
    assert out.tolist() == [y for _, y in MIX64_KNOWN]


def test_mix64_does_not_modify_input_and_keeps_shape() -> None:
    xs = arr([1, 2, 3, 4]).reshape(2, 2)
    before = xs.copy()
    out = cs.mix64(xs)
    assert out.shape == (2, 2)
    np.testing.assert_array_equal(xs, before)


def test_mix64_empty() -> None:
    out = cs.mix64(arr([]))
    assert out.dtype == np.uint64 and len(out) == 0


# ----------------------------------------------------------------------------- minhash


@pytest.mark.parametrize(("values", "expected"), MINHASH_KNOWN)
def test_minhash_known_answers(values: list[int], expected: tuple[int, ...]) -> None:
    sig = cs.minhash_signature(arr(values), 4)
    assert sig == expected
    assert all(type(v) is int for v in sig)


def test_minhash_ignores_order_repeats_and_missing() -> None:
    base = cs.minhash_signature(arr([1, 2, 3]), 4)
    assert cs.minhash_signature(arr([3, 0, 1, 2, 2, 0, 3]), 4) == base


def test_minhash_empty_and_all_missing() -> None:
    assert cs.minhash_signature(arr([]), 5) == (cs.EMPTY_SLOT,) * 5
    assert cs.minhash_signature(arr([0, 0]), 3) == (cs.EMPTY_SLOT,) * 3


def test_minhash_prefix_property() -> None:
    # Slot i depends only on i, so a smaller k is a prefix of a larger k.
    xs = hashes_of(0, 50)
    assert cs.minhash_signature(xs, 64)[:16] == cs.minhash_signature(xs, 16)


def test_minhash_bad_k() -> None:
    with pytest.raises(ValueError):
        cs.minhash_signature(arr([1]), 0)


# ----------------------------------------------------------------------------- bottom-k


def test_bottom_k_basic() -> None:
    assert cs.bottom_k(arr([9, 3, 0, 7, 3, 1]), 3) == (1, 3, 7)
    assert cs.bottom_k(arr([9, 3]), 5) == (3, 9)
    assert cs.bottom_k(arr([0, 0]), 5) == ()
    assert cs.bottom_k(arr([2**64 - 1, 5]), 2) == (5, 2**64 - 1)
    assert all(type(v) is int for v in cs.bottom_k(arr([5, 6]), 2))


def test_bottom_k_bad_k() -> None:
    with pytest.raises(ValueError):
        cs.bottom_k(arr([1]), 0)


# ----------------------------------------------------------------------------- value_sketch


@pytest.mark.parametrize("method", METHODS)
def test_value_sketch_fields(method: object) -> None:
    xs = np.concatenate([hashes_of(0, 300), hashes_of(0, 300), arr([0, 0])])
    vs = cs.value_sketch(xs, method, 32)
    assert vs.method == method and vs.k == 32 and vs.n_distinct == 300
    assert len(vs.values) == 32
    if method == BOTTOMK:
        assert vs.values == cs.bottom_k(xs, 32)
    else:
        assert vs.values == cs.minhash_signature(xs, 32)


def test_value_sketch_small_bottom_k_holds_whole_set() -> None:
    vs = cs.value_sketch(arr([5, 1, 5, 0]), BOTTOMK, 8)
    assert vs.n_distinct == 2 and vs.values == (1, 5)


def test_value_sketch_is_frozen() -> None:
    vs = cs.value_sketch(arr([1]), BOTTOMK, 4)
    with pytest.raises(dataclasses.FrozenInstanceError):
        vs.k = 5


def test_value_sketch_bad_k() -> None:
    with pytest.raises(ValueError):
        cs.value_sketch(arr([1]), BOTTOMK, 0)


# ----------------------------------------------------------------------------- estimators


@pytest.mark.parametrize("method", METHODS)
def test_identical_and_disjoint_sets(method: object) -> None:
    a = cs.value_sketch(hashes_of(0, 1000), method, 64)
    b = cs.value_sketch(hashes_of(0, 1000), method, 64)
    c = cs.value_sketch(hashes_of(5000, 6000), method, 64)
    assert cs.estimate_jaccard(a, b) == 1.0
    assert cs.estimate_containment(a, b) == 1.0
    assert cs.estimate_jaccard(a, c) == 0.0
    assert cs.estimate_containment(a, c) == 0.0


@pytest.mark.parametrize("method", METHODS)
def test_empty_sets_give_zero(method: object) -> None:
    empty = cs.value_sketch(arr([]), method, 16)
    full = cs.value_sketch(hashes_of(0, 10), method, 16)
    for x, y in [(empty, full), (full, empty), (empty, empty)]:
        assert cs.estimate_jaccard(x, y) == 0.0
        assert cs.estimate_containment(x, y) == 0.0


def test_estimators_refuse_mismatched_sketches() -> None:
    xs = hashes_of(0, 10)
    a = cs.value_sketch(xs, BOTTOMK, 16)
    for other in (cs.value_sketch(xs, MINHASH, 16), cs.value_sketch(xs, BOTTOMK, 32)):
        with pytest.raises(ValueError):
            cs.estimate_jaccard(a, other)
        with pytest.raises(ValueError):
            cs.estimate_containment(a, other)


def test_bottom_k_complete_sketches_are_exact() -> None:
    a = cs.value_sketch(hashes_of(0, 30), BOTTOMK, 64)  # 30 values
    b = cs.value_sketch(hashes_of(20, 60), BOTTOMK, 64)  # 40 values, 10 shared
    assert cs.estimate_containment(a, b) == 10 / 30
    assert cs.estimate_containment(b, a) == 10 / 40
    assert cs.estimate_jaccard(a, b) == 10 / 60


def test_bottom_k_true_subset_gives_exactly_one() -> None:
    # Any true subset: every sampled hash of the child is also sampled in the parent.
    child = cs.value_sketch(hashes_of(0, 3000), BOTTOMK, 64)
    parent = cs.value_sketch(hashes_of(0, 20000), BOTTOMK, 64)
    assert cs.estimate_containment(child, parent) == 1.0


def test_bottom_k_threshold_uses_smaller_cut() -> None:
    # a is complete; b is cut at its 4th value. Only hashes <= b's cut count.
    a = cs.ValueSketch(method=BOTTOMK, k=4, n_distinct=3, values=(2, 50, 90))
    b = cs.ValueSketch(method=BOTTOMK, k=4, n_distinct=100, values=(2, 10, 20, 60))
    # t = 60: A' = {2, 50}, B' = {2, 10, 20, 60}; shared {2}.
    assert cs.estimate_containment(a, b) == 0.5
    assert cs.estimate_jaccard(a, b) == 1 / 5


def test_bottom_k_empty_restricted_set() -> None:
    a = cs.ValueSketch(method=BOTTOMK, k=2, n_distinct=2, values=(100, 200))
    b = cs.ValueSketch(method=BOTTOMK, k=2, n_distinct=50, values=(1, 2))
    assert cs.estimate_containment(a, b) == 0.0


def test_minhash_formulas_on_handmade_sketches() -> None:
    a = cs.ValueSketch(method=MINHASH, k=4, n_distinct=300, values=(1, 2, 3, 4))
    b = cs.ValueSketch(method=MINHASH, k=4, n_distinct=100, values=(1, 2, 9, 9))
    j = 0.5
    assert cs.estimate_jaccard(a, b) == j
    assert cs.estimate_containment(a, b) == pytest.approx(j * 400 / (1.5 * 300))
    assert cs.estimate_containment(b, a) == 1.0  # the formula gives 4/3, clamped to 1


@pytest.mark.parametrize("method", METHODS)
def test_estimates_are_close_on_large_sets(method: object) -> None:
    k = 256
    parent = cs.value_sketch(hashes_of(0, 10000), method, k)
    child = cs.value_sketch(hashes_of(0, 1000), method, k)
    half = cs.value_sketch(hashes_of(5000, 15000), method, k)
    assert cs.estimate_containment(child, parent) == pytest.approx(1.0, abs=0.1)
    assert cs.estimate_containment(parent, child) == pytest.approx(0.1, abs=0.05)
    assert cs.estimate_containment(half, parent) == pytest.approx(0.5, abs=0.12)
    assert cs.estimate_jaccard(half, parent) == pytest.approx(1 / 3, abs=0.1)


@pytest.mark.parametrize("method", METHODS)
def test_estimates_are_floats_in_range(method: object) -> None:
    a = cs.value_sketch(hashes_of(0, 500), method, 32)
    b = cs.value_sketch(hashes_of(250, 2000), method, 32)
    for v in (cs.estimate_jaccard(a, b), cs.estimate_containment(a, b)):
        assert isinstance(v, float) and 0.0 <= v <= 1.0


# ----------------------------------------------------------------------------- shapes, stats


@pytest.mark.parametrize(
    ("text", "shape"),
    [
        ("Paris", "Aa"),
        ("AB-123", "A-9"),
        ("東京", "L"),
        ("hello world", "a a"),
        ("e.g.", "a.a."),
        ("  ", " "),
        ("", ""),
        ("x--y", "a-a"),
        ("Ünïcödé", "Aa"),
        ("2020-01-31", "9-9-9"),
        ("a\tb", "a a"),
        ("Zürich 8001", "Aa 9"),
        ("Ⅷ", "Ⅷ"),  # Roman numeral: isupper() but not a letter, so it stays itself
        ("Ⓐb", "Ⓐa"),  # circled A: not a letter either
    ],
)
def test_value_shape(text: str, shape: str) -> None:
    assert cs.value_shape(text) == shape


def test_pattern_signature() -> None:
    col = pd.Series(["Paris", "Lyon", "AB-1", None, "ab", "CD-22", "Nice"], dtype="string")
    sig = cs.pattern_signature(col, SALT)
    expected = sorted(
        [
            (h.hash_value("Aa", SALT), 3 / 6),
            (h.hash_value("A-9", SALT), 2 / 6),
            (h.hash_value("a", SALT), 1 / 6),
        ],
        key=lambda p: (-p[1], p[0]),
    )
    assert sig == tuple(expected)


def test_pattern_signature_keeps_top_n_with_hash_tiebreak() -> None:
    texts = ["a", "A", "9", "a9", "A9", "a-", "A-", "9-", "a 9", "A a"]  # 10 shapes, once each
    sig = cs.pattern_signature(pd.Series(texts, dtype="string"), SALT)
    assert len(sig) == cs.N_PATTERNS
    all_hashes = sorted(h.hash_value(cs.value_shape(t), SALT) for t in texts)
    assert [p[0] for p in sig] == all_hashes[: cs.N_PATTERNS]
    assert all(p[1] == 0.1 for p in sig)
    assert len(cs.pattern_signature(pd.Series(texts, dtype="string"), SALT, n=3)) == 3


def test_pattern_signature_empty() -> None:
    assert cs.pattern_signature(pd.Series([None, None], dtype="string"), SALT) == ()


def test_numeric_quantiles() -> None:
    v = np.arange(1.0, 102.0)  # 1 .. 101
    q = cs.numeric_quantiles(v)
    assert len(q) == 19 and all(type(x) is float for x in q)
    assert q == tuple(np.quantile(v, cs.QUANTILE_POINTS, method="linear").tolist())
    assert (q[0], q[9], q[-1]) == pytest.approx((6.0, 51.0, 96.0))
    assert cs.numeric_quantiles(np.array([], dtype=np.float64)) == ()


def test_decimal_histogram() -> None:
    v = np.array([1.0, 2.0, 0.5, 0.25, 0.125, 3.0, 1 / 3, 0.1])
    hist = cs.decimal_histogram(v)
    assert len(hist) == ct.MAX_DECIMALS + 1
    assert hist[0] == 3 / 8 and hist[1] == 2 / 8 and hist[2] == 1 / 8 and hist[3] == 1 / 8
    assert hist[ct.MAX_DECIMALS] == 1 / 8
    assert sum(hist) == pytest.approx(1.0)
    assert cs.decimal_histogram(np.array([], dtype=np.float64)) == (0.0,) * (ct.MAX_DECIMALS + 1)


# ----------------------------------------------------------------------------- sketch_column


def _numeric_frame() -> pd.DataFrame:
    rng = np.random.default_rng(3)
    income = rng.integers(10_000, 90_000, 500).astype("float64")
    income[[3, 70]] = np.nan
    return pd.DataFrame(
        {
            "income": income,
            "score": np.round(rng.uniform(0, 10, 500), 2),
            "city": rng.choice(["Paris", "Lyon", "AB-1", "Nice"], 500),
            "note": [f"item {i} ok" for i in range(500)],
            "flag": rng.integers(0, 2, 500),
        }
    )


@pytest.mark.parametrize("method", METHODS)
def test_sketch_numeric_column(method: object) -> None:
    values, info = info_for(_numeric_frame(), "income")
    assert info.kind == ct.ColumnKind.NUMERIC
    sk = cs.sketch_column(values, info, salt=SALT, method=method, k=64)
    assert sk.name == "income" and sk.kind == ct.ColumnKind.NUMERIC
    assert sk.n_rows == 500 and sk.null_rate == 2 / 500
    assert sk.n_distinct == info.n_distinct and sk.decimals == 0
    assert sk.sensitive is info.low_cardinality
    assert sk.exact == cs.value_sketch(h.hash_column(values, SALT), method, 64)
    floats = values.dropna().to_numpy(dtype=np.float64)
    ladder = h.resolution_ladder(0, float(np.abs(floats).max()))
    assert [s for s, _ in sk.rounded] == list(ladder) and len(ladder) > 0
    for step, vs in sk.rounded:
        assert vs == cs.value_sketch(h.hash_column_rounded(values, step, SALT), method, 64)
    assert sk.quantiles == cs.numeric_quantiles(floats)
    assert sk.decimal_hist == cs.decimal_histogram(floats)
    assert sk.patterns == ()


def test_sketch_float_column_uses_its_decimals() -> None:
    values, info = info_for(_numeric_frame(), "score")
    sk = cs.sketch_column(values, info, salt=SALT)
    assert sk.decimals == info.decimals == 2
    floats = values.dropna().to_numpy(dtype=np.float64)
    assert [s for s, _ in sk.rounded] == list(h.resolution_ladder(2, float(np.abs(floats).max())))
    assert sk.rounded[0][0] == 0.02


def test_sketch_resolutions_off_and_max_levels() -> None:
    values, info = info_for(_numeric_frame(), "income")
    assert cs.sketch_column(values, info, salt=SALT, resolutions=False).rounded == ()
    sk = cs.sketch_column(values, info, salt=SALT, max_levels=3)
    assert [s for s, _ in sk.rounded] == [2.0, 5.0, 10.0]
    assert cs.sketch_column(values, info, salt=SALT, max_levels=0).rounded == ()


def test_sketch_categorical_column() -> None:
    values, info = info_for(_numeric_frame(), "city")
    assert info.kind == ct.ColumnKind.CATEGORICAL
    sk = cs.sketch_column(values, info, salt=SALT)
    assert sk.rounded == () and sk.quantiles is None and sk.decimal_hist is None
    assert sk.decimals is None and sk.sensitive is True
    assert sk.patterns == cs.pattern_signature(values, SALT)
    assert sk.exact.n_distinct == 4


def test_sketch_text_column() -> None:
    values, info = info_for(_numeric_frame(), "note")
    assert info.kind == ct.ColumnKind.TEXT
    sk = cs.sketch_column(values, info, salt=SALT)
    assert sk.patterns == ((h.hash_value("a 9 a", SALT), 1.0),)
    assert sk.sensitive is False and sk.rounded == ()


def test_sketch_boolean_column() -> None:
    values, info = info_for(_numeric_frame(), "flag")
    assert info.kind == ct.ColumnKind.BOOLEAN
    sk = cs.sketch_column(values, info, salt=SALT)
    assert sk.rounded == () and sk.quantiles is None and sk.decimal_hist is None
    assert sk.patterns == () and sk.sensitive is True and sk.exact.n_distinct == 2


def test_sketch_ignores_index() -> None:
    values, info = info_for(_numeric_frame(), "income")
    a = cs.sketch_column(values, info, salt=SALT)
    b = cs.sketch_column(values.set_axis(np.arange(1000, 1500)), info, salt=SALT)
    assert a == b


def test_sketch_column_errors() -> None:
    df = _numeric_frame()
    df["row_id"] = np.arange(500)
    table = canon.canonicalize(df)
    dropped = next(c for c in table.columns if c.name == "row_id")
    assert not dropped.kept
    values, info = info_for(df, "income")
    with pytest.raises(ValueError):
        cs.sketch_column(df["row_id"], dropped, salt=SALT)
    with pytest.raises(ValueError):
        cs.sketch_column(values, info, salt=SALT, k=0)
    with pytest.raises(ValueError):
        cs.sketch_column(values, info, salt=SALT, max_levels=-1)


def test_sketch_salt_changes_hashes() -> None:
    values, info = info_for(_numeric_frame(), "city")
    a = cs.sketch_column(values, info, salt=SALT)
    b = cs.sketch_column(values, info, salt=SALT + "x")
    assert set(a.exact.values).isdisjoint(b.exact.values)
    assert {p[0] for p in a.patterns}.isdisjoint({p[0] for p in b.patterns})


def test_sketch_is_one_way_for_text() -> None:
    values, info = info_for(_numeric_frame(), "city")
    sk = cs.sketch_column(values, info, salt=SALT)
    dump = repr(sk)
    for raw in ("Paris", "Lyon", "Nice", "AB-1"):
        assert raw not in dump


def test_size_bytes() -> None:
    values, info = info_for(_numeric_frame(), "income")
    sk = cs.sketch_column(values, info, salt=SALT, k=32)
    sketches = [sk.exact] + [vs for _, vs in sk.rounded]
    expected = (
        cs.COLUMN_OVERHEAD_BYTES
        + sum(cs.VALUE_SKETCH_OVERHEAD_BYTES + 8 * len(vs.values) for vs in sketches)
        + 8 * 19
        + 8 * (ct.MAX_DECIMALS + 1)
    )
    assert sk.size_bytes() == expected
    small = cs.sketch_column(values, info, salt=SALT, k=8)
    assert small.size_bytes() < sk.size_bytes()
    cat_values, cat_info = info_for(_numeric_frame(), "city")
    cat = cs.sketch_column(cat_values, cat_info, salt=SALT, k=32)
    assert cat.size_bytes() == (
        cs.COLUMN_OVERHEAD_BYTES + cs.VALUE_SKETCH_OVERHEAD_BYTES + 8 * 4 + 16 * len(cat.patterns)
    )


# ----------------------------------------------------------------------------- golden example


def test_golden_rounded_children_are_fully_contained() -> None:
    g = build_golden()
    a_vals, a_info = info_for(g.tables["A"], "income")
    b_vals, b_info = info_for(g.tables["B"], "income")
    d_vals, d_info = info_for(g.tables["D"], "income")
    a = cs.sketch_column(a_vals, a_info, salt=SALT)
    b = cs.sketch_column(b_vals, b_info, salt=SALT)
    d = cs.sketch_column(d_vals, d_info, salt=SALT)
    a_levels = dict(a.rounded)
    assert cs.estimate_containment(b.exact, a_levels[1000.0]) == 1.0
    assert cs.estimate_containment(d.exact, a_levels[500.0]) == 1.0
    # Without rounding, the children barely match the parent's exact values.
    assert cs.estimate_containment(b.exact, a.exact) < 0.2
