"""Golden example, Phase 4: the frozen models on the golden tables (spec: <golden_example>).

Checks what Phase 4 promises on the five golden tables:
- A -> B and A -> D are predicted PARENT_OF, with A as the parent;
- the false friend C and the unrelated table E are scored low against A;
- swapping the order of a pair gives the same relatedness and the opposite direction;
- the evidence text holds no cell values.

It needs the frozen bundle written by `eval/phase4_validation.py`
(`data/cache/models/phase4_bundle.pkl`, gitignored). Where the bundle is missing, as
on CI, the test is skipped. When `results/phase4_validation.json` exists, the
bundle's SHA-256 must match the one recorded there, so the checks run on the model
the report describes.
"""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

from datasetdna.config import load_settings
from tests.golden.generate import build_golden
from tests.owner import import_owner_module

canon = import_owner_module("datasetdna.canonical.canonicalize")
ts = import_owner_module("datasetdna.fingerprint.table_sketch")
cm = import_owner_module("datasetdna.align.column_matcher")
pf = import_owner_module("datasetdna.features.pair_features")
tr = import_owner_module("datasetdna.models.train")
settings_mod = import_owner_module("datasetdna.fingerprint.settings")
from datasetdna.models import evidence as ev  # noqa: E402  (needs the owner modules above)

SALT = "datasetdna-golden-salt"
ROOT = Path(__file__).resolve().parents[2]
RESULT = ROOT / "results" / "phase4_validation.json"


def bundle_path() -> Path:
    return load_settings().data_cache_dir / "models" / "phase4_bundle.pkl"


@pytest.fixture(scope="module")
def bundle() -> Any:
    path = bundle_path()
    if not path.exists():
        pytest.skip("frozen Phase 4 bundle not present; run eval/phase4_validation.py")
    if RESULT.exists():
        want = json.loads(RESULT.read_text(encoding="utf-8"))["result"]["bundle"]["sha256"]
        assert hashlib.sha256(path.read_bytes()).hexdigest() == want, "bundle differs from report"
    return tr.load(path)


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


def features(sketches: dict[str, Any], a: str, b: str) -> np.ndarray:
    sa, sb = sketches[a], sketches[b]
    row = pf.pair_features(sa, sb, cm.match_columns(sb, sa), cm.match_columns(sa, sb))
    return np.array([list(row.values())], dtype=np.float64)


@pytest.mark.parametrize("child", ["B", "D"])
def test_children_of_a_are_parent_of_pointing_from_a(
    bundle: Any, sketches: dict[str, Any], child: str
) -> None:
    pred = tr.predict(bundle, features(sketches, "A", child))
    assert pred.p_related[0] >= 0.5
    assert int(np.argmax(pred.p_edge[0])) == 0  # PARENT_OF
    assert pred.direction[0] == "A_IS_PARENT"


@pytest.mark.parametrize("child", ["B", "D"])
def test_swapping_the_order_flips_only_the_direction(
    bundle: Any, sketches: dict[str, Any], child: str
) -> None:
    given = tr.predict(bundle, features(sketches, "A", child))
    swapped = tr.predict(bundle, features(sketches, child, "A"))
    np.testing.assert_allclose(swapped.p_related, given.p_related, atol=1e-9)
    assert swapped.direction[0] == "B_IS_PARENT"


@pytest.mark.parametrize("other", ["C", "E"])
def test_false_friend_and_unrelated_score_low(
    bundle: Any, sketches: dict[str, Any], other: str
) -> None:
    pred = tr.predict(bundle, features(sketches, "A", other))
    assert pred.p_related[0] < 0.5


def test_evidence_has_no_cell_values(bundle: Any, golden: Any, sketches: dict[str, Any]) -> None:
    rows = np.vstack([features(sketches, "A", t) for t in ("B", "C", "D", "E")])
    text = json.dumps([e.to_dict() for e in ev.explain(bundle, rows)])
    for name, df in golden.tables.items():
        strings = {str(v) for col in df.select_dtypes(exclude="number") for v in df[col]}
        assert not {s for s in strings if re.search(rf"\b{re.escape(s)}\b", text)}, name
