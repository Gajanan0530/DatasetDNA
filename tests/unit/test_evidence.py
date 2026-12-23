"""Tests for datasetdna/models/evidence.py, including the privacy scan on evidence text."""

from __future__ import annotations

import json
import math
import re
from typing import Any

import numpy as np
import pandas as pd
import pytest

from tests.golden.generate import build_golden
from tests.owner import import_owner_module
from tests.relation_helpers import COL, NAMES, synthetic

tr = import_owner_module("datasetdna.models.train")
rm = import_owner_module("datasetdna.models.relation")
canon = import_owner_module("datasetdna.canonical.canonicalize")
ts = import_owner_module("datasetdna.fingerprint.table_sketch")
cm = import_owner_module("datasetdna.align.column_matcher")
pf = import_owner_module("datasetdna.features.pair_features")
settings_mod = import_owner_module("datasetdna.fingerprint.settings")
from datasetdna.models import evidence as ev  # noqa: E402  (needs the owner modules above)

SEED = 5


@pytest.fixture(scope="module")
def bundle() -> Any:
    x, edge, labels = synthetic(n_per_edge=60, seed=2)
    groups = [f"g{i % 10}" for i in range(len(edge))]
    b, _ = tr.train_final(x, edge, labels, groups, code_sha="test", seed=SEED)
    return b


@pytest.fixture(scope="module")
def rows() -> np.ndarray:
    x, _, _ = synthetic(n_per_edge=8, seed=9)
    return x


# --------------------------------------------------------------------------- mechanics


def test_swap_source_matches_owner_swap(rows: np.ndarray) -> None:
    x = np.arange(1, len(NAMES) + 1, dtype=float)[None, :]
    np.testing.assert_array_equal(np.abs(rm.swap_features(x)), x[:, ev.swap_source()])
    np.testing.assert_allclose(ev._swap(rows), rm.swap_features(rows))
    assert sorted(ev.swap_source().tolist()) == list(range(len(NAMES)))


def test_treeshap_adds_up_to_the_margin(bundle: Any, rows: np.ndarray) -> None:
    from xgboost import DMatrix

    model = bundle.direction._model
    raw = model.get_booster().predict(DMatrix(rows), pred_contribs=True)
    margin = model.get_booster().predict(DMatrix(rows), output_margin=True)
    np.testing.assert_allclose(raw.sum(axis=1), margin, rtol=1e-4, atol=1e-4)


def test_direction_shap_is_antisymmetric(bundle: Any, rows: np.ndarray) -> None:
    phi = ev.direction_shap(bundle, rows)
    phi_sw = ev.direction_shap(bundle, ev._swap(rows))
    np.testing.assert_allclose(phi_sw[:, ev.swap_source()], -phi, atol=1e-5)


def test_related_shap_is_symmetric(bundle: Any, rows: np.ndarray) -> None:
    phi = ev.related_shap(bundle, rows)
    phi_sw = ev.related_shap(bundle, ev._swap(rows))
    np.testing.assert_allclose(phi_sw[:, ev.swap_source()], phi, atol=1e-5)


def test_shapes(bundle: Any, rows: np.ndarray) -> None:
    assert ev.related_shap(bundle, rows).shape == rows.shape
    assert ev.direction_shap(bundle, rows).shape == rows.shape


def test_every_feature_has_a_sentence() -> None:
    for name in NAMES:
        text = ev.describe(name, 0.5)
        assert isinstance(text, str) and text
        assert "could not be measured" in ev.describe(name, math.nan)
    assert ev.describe("ab_row_ratio", 0.25).startswith("if A is the parent: B has 0.25")
    assert ev.describe("ba_share_new", 0.5).startswith("if B is the parent: 50% of A's")
    assert "1,000 rows" in ev.describe("log_rows_min", math.log1p(1000))


def test_top_reasons_order_and_sign() -> None:
    phi = np.zeros(len(NAMES))
    phi[COL["ab_containment_wmean"]] = 0.9
    phi[COL["name_jaccard"]] = 0.2
    phi[COL["ab_row_ratio"]] = -0.5
    x = np.full(len(NAMES), 0.5)
    pos = ev.top_reasons(phi, x, sign=1, k=3)
    assert [r.feature for r in pos] == ["ab_containment_wmean", "name_jaccard"]
    neg = ev.top_reasons(phi, x, sign=-1, k=3)
    assert [r.feature for r in neg] == ["ab_row_ratio"]
    assert neg[0].shap == -0.5 and neg[0].group == "shape"


def test_explain_matches_predict(bundle: Any, rows: np.ndarray) -> None:
    out = ev.explain(bundle, rows)
    pred = tr.predict(bundle, rows)
    assert len(out) == rows.shape[0]
    for i, e in enumerate(out):
        assert e.p_related == round(float(pred.p_related[i]), 4)
        assert e.direction == pred.direction[i]
        assert e.summary
        if e.direction == "A_IS_PARENT":
            assert all(r.shap > 0 for r in e.direction_for)
        elif e.direction == "B_IS_PARENT":
            assert all(r.shap < 0 for r in e.direction_for)
        else:
            assert e.direction_for == []
        if e.edge_type != "PARENT_OF":
            assert "parent (" not in e.summary and "Likely changes" not in e.summary
        elif e.direction == "UNDETERMINED":
            assert "not decided" in e.summary
        assert "100%" not in e.summary
        json.dumps(e.to_dict())


def test_pct_never_claims_certainty() -> None:
    assert ev.pct(1.0) == "over 99%" and ev.pct(0.0) == "under 1%" and ev.pct(0.5) == "50%"


def test_parent_rows_cite_value_containment(bundle: Any) -> None:
    x, edge, _ = synthetic(n_per_edge=10, seed=21)
    par = [i for i, e in enumerate(edge) if e == "PARENT_OF"]
    out = ev.explain(bundle, x[par])
    cited = [r.feature for e in out for r in e.related_for]
    assert any("containment" in f for f in cited)


# --------------------------------------------------------------------------- privacy


def _sketch(df: pd.DataFrame) -> Any:
    return ts.sketch_table(
        canon.canonicalize(df), salt="evidence-test", settings=settings_mod.chosen_settings()
    )


def _cell_tokens(value: object) -> set[str]:
    """Ways a cell value could be written in text."""
    if isinstance(value, float | np.floating):
        if not np.isfinite(value):
            return set()
        out = {repr(float(value)), f"{float(value):.2f}", f"{float(value):g}"}
        if float(value).is_integer():
            out.add(str(int(value)))
        return out
    return {str(value)}


_TOKEN = re.compile(r"[A-Za-z_][A-Za-z_0-9]*|-?\d[\d,]*(?:\.\d+)?%?")


def _text_tokens(text: str) -> set[str]:
    out = set()
    for tok in _TOKEN.findall(text):
        if tok.endswith("%"):
            continue  # shares, never cell values
        out.add(tok.replace(",", "") if tok[0].isdigit() or tok[0] == "-" else tok)
    return out


def row_tuples_in(text: str, df: pd.DataFrame) -> int:
    """How many rows of ``df`` have two or more of their cell values in ``text``."""
    tokens = _text_tokens(text)
    hits = 0
    for row in df.itertuples(index=False):
        found = sum(1 for v in row if _cell_tokens(v) & tokens)
        hits += found >= 2
    return hits


def test_row_tuple_scanner_catches_a_leak() -> None:
    df = pd.DataFrame({"city": ["city_07", "city_03"], "income": [52341.5, 1.0]})
    assert row_tuples_in("A row: city_07 earns 52341.5", df) == 1
    assert row_tuples_in("city_07 is mentioned alone", df) == 0


def test_golden_evidence_holds_no_row_tuples_or_cell_strings(bundle: Any) -> None:
    golden = build_golden()
    sk = {name: _sketch(df) for name, df in golden.tables.items()}
    names = sorted(sk)
    feats, pairs = [], []
    for a in names:
        for b in names:
            if a != b:
                ab, ba = cm.match_columns(sk[b], sk[a]), cm.match_columns(sk[a], sk[b])
                feats.append(list(pf.pair_features(sk[a], sk[b], ab, ba).values()))
                pairs.append((a, b))
    out = ev.explain(bundle, np.array(feats, dtype=float))
    text = "\n".join(json.dumps(e.to_dict()) for e in out)
    for name, df in golden.tables.items():
        assert row_tuples_in(text, df) == 0, name
        strings = {str(v) for col in df.select_dtypes(exclude="number") for v in df[col]}
        assert not {s for s in strings if re.search(rf"\b{re.escape(s)}\b", text)}, name
