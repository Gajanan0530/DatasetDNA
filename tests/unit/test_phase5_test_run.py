"""Tests for the single test run's guards and helpers (eval/phase5_test_run.py)."""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pytest

from tests.owner import import_owner_module

for _m in ("models.train", "models.calibrate"):
    import_owner_module(f"datasetdna.{_m}")
import_owner_module("eval.metrics")
from eval import phase5_test_corpus as tc  # noqa: E402
from eval import phase5_test_run as tr5  # noqa: E402
from eval.phase3_corpus import HIDDEN_SUFFIX  # noqa: E402  (needs the owner modules above)


def test_frozen_bundle_sha_matches_d048_result() -> None:
    import json

    body = json.loads(Path("results/phase4_validation.json").read_text(encoding="utf-8"))
    assert body["result"]["bundle"]["sha256"] == tr5.FROZEN_BUNDLE_SHA


def test_check_bundle_refuses_another_file(tmp_path: Path) -> None:
    f = tmp_path / "b.pkl"
    f.write_bytes(b"not the bundle")
    with pytest.raises(RuntimeError, match="frozen bundle"):
        tr5.check_bundle(f)
    tr5.check_bundle(f, want=hashlib.sha256(b"not the bundle").hexdigest())


def test_check_not_run(tmp_path: Path) -> None:
    path = tmp_path / "phase5_test.json"
    tr5.check_not_run(path, rerun_identical=False)  # first run: allowed
    with pytest.raises(RuntimeError):
        tr5.check_not_run(path, rerun_identical=True)  # nothing to compare with
    path.write_text("{}")
    with pytest.raises(RuntimeError, match="scored once"):
        tr5.check_not_run(path, rerun_identical=False)
    tr5.check_not_run(path, rerun_identical=True)


def test_check_frozen(tmp_path: Path) -> None:
    (tmp_path / "test.jsonl").write_text('{"pair_id": "x"}\n')
    good = hashlib.sha256((tmp_path / "test.jsonl").read_bytes()).hexdigest()
    (tmp_path / "TEST_FROZEN.sha256").write_text(f"{good}  test.jsonl\n")
    assert tc.check_frozen(tmp_path) == good
    (tmp_path / "test.jsonl").write_text('{"pair_id": "y"}\n')
    with pytest.raises(RuntimeError, match="differs from frozen"):
        tc.check_frozen(tmp_path)


def test_repo_test_manifest_is_still_frozen() -> None:
    tc.check_frozen()


def test_ci_reports_value_interval_and_count() -> None:
    y = np.array([1.0, 0.0, 1.0, 1.0])
    out = tr5.ci(lambda i: float(y[i].mean()), ["a", "a", "b", "b"], seed=0)
    assert out["value"] == 0.75 and out["n_valid"] == tr5.N_BOOT
    lo, hi = out["ci95"]
    assert lo <= 0.75 <= hi


def test_related_block_without_chances_has_no_calibration() -> None:
    rng = np.random.default_rng(0)
    y = rng.random(40) < 0.5
    p = np.where(y, 0.8, 0.2) + rng.normal(0, 0.05, 40)
    groups = [f"g{i % 5}" for i in range(40)]
    with_c = tr5.related_block(y, np.clip(p, 0, 1), groups, seed=1)
    assert {"precision", "recall", "f1", "auc", "ece", "brier"} <= set(with_c)
    raw = tr5.related_block(y, p * 10, groups, seed=1, pred=p > 0.5, chances=False)
    assert "ece" not in raw and raw["f1"]["value"] == with_c["f1"]["value"]


def test_direction_block_all_a_truth() -> None:
    dec = ["A_IS_PARENT", "B_IS_PARENT", "UNDETERMINED", "A_IS_PARENT"]
    out = tr5.direction_block(dec, ["g1", "g1", "g2", "g2"], seed=0)
    assert out["n"] == 4 and out["decided"] == 3
    assert out["accuracy"]["value"] == round(2 / 3, 4)
    assert out["abstain_rate"]["value"] == 0.25


def test_hidden_copies_are_skipped() -> None:
    pairs = tc.load_test_pairs()
    keys = tc.hidden_keys(pairs)
    assert all(k.endswith(HIDDEN_SUFFIX) for k in keys)
    assert len(keys) == len({p.b.key() for p in pairs if p.edge == "PARENT_OF"})


def _fake_run(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, result: dict[str, float]) -> Path:
    preds = tmp_path / "predictions.json"
    monkeypatch.setattr(tr5, "run", lambda: (result, {"p1": 0.9}))
    monkeypatch.setattr(tr5, "predictions_path", lambda: preds)
    monkeypatch.setattr(tr5, "stamp", lambda: {})
    monkeypatch.setattr(tr5, "configure_logging", lambda: None)
    return preds


def test_identical_rerun_saves_its_predictions(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """A fresh clone has no predictions cache; the error analysis needs it."""
    import json

    committed = tmp_path / "phase5_test.json"
    committed.write_text(json.dumps({"result": {"f1": 0.5}}), encoding="utf-8")
    monkeypatch.setattr(tr5, "result_path", lambda *a: committed)
    preds = _fake_run(monkeypatch, tmp_path, {"f1": 0.5})
    tr5.main(["--rerun-identical"])
    assert json.loads(preds.read_text(encoding="utf-8")) == {"p1": 0.9}


def test_a_differing_rerun_saves_nothing(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    import json

    committed = tmp_path / "phase5_test.json"
    committed.write_text(json.dumps({"result": {"f1": 0.5}}), encoding="utf-8")
    monkeypatch.setattr(tr5, "result_path", lambda *a: committed)
    preds = _fake_run(monkeypatch, tmp_path, {"f1": 0.6})
    with pytest.raises(SystemExit, match="does not reproduce"):
        tr5.main(["--rerun-identical"])
    assert not preds.exists()
