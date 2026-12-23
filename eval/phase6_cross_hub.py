"""Phase 6 cross-hub test: train on UCI injections, test on real OpenML families (D-055, D-057).

    uv run python -m eval.phase6_cross_hub corpus     # sketch the v3-uci benchmark tables
    uv run python -m eval.phase6_cross_hub features   # the owner's 51 pair features
    uv run python -m eval.phase6_cross_hub train      # owner's train.py, unchanged
    uv run python -m eval.phase6_cross_hub score      # real families: UCI model vs frozen model

- The benchmark is `benchmark/manifests/v3-uci/`, built by the unchanged generator from
  `benchmark/uci_tables.yaml`. No UCI base overlaps the OpenML side (D-057).
- Training uses train + val of v3-uci with the same seed, folds and threshold rule as
  Phase 4 (D-044). Nothing is tuned on OpenML data.
- The v3-uci test split is the UCI model's own held-out check; it is scored once, here.
- The real-family features are the ones `eval/phase6_real_families.py` computed: features
  do not depend on the model, so both models see the same rows.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from collections.abc import Sequence
from multiprocessing import get_context
from pathlib import Path
from typing import Any

import numpy as np

from benchmark import real_families as rf
from benchmark.base_tables import load_registry
from benchmark.build_benchmark import CachedLoader
from benchmark.build_uci_registry import UCI_REGISTRY_PATH
from benchmark.manifest import MANIFEST_ROOT, load_split
from benchmark.recipes import PairRecipe
from datasetdna.config import load_settings
from datasetdna.fingerprint.settings import chosen_settings
from datasetdna.fingerprint.table_sketch import FingerprintSettings
from datasetdna.index.store import SketchStore
from datasetdna.logging import configure_logging, get_logger
from datasetdna.models import train as tr
from datasetdna.models.relation import EDGE_TYPES
from datasetdna.results import stamp, write_result
from eval import phase3_corpus as pc
from eval import phase4_features as f4
from eval import phase4_validation as v4
from eval import phase5_test_run as tr5
from eval import phase6_hand_check as hc
from eval import phase6_real_families as p6
from eval import phase6_sketch as s6

log = get_logger(__name__)
MANIFEST_VERSION = "v3-uci"
TRAIN_SPLITS = ("train", "val")
RESULT_NAME = "phase6_cross_hub"


def work_dir() -> Path:
    return pc.corpus_dir().parent / "phase6_uci"


def store_path() -> Path:
    return work_dir() / "sketches.sqlite"


def features_dir() -> Path:
    return work_dir() / "features"


def bundle_path() -> Path:
    return load_settings().data_cache_dir / "models" / "uci_bundle.pkl"


def load_pairs(splits: Sequence[str]) -> list[PairRecipe]:
    pairs: list[PairRecipe] = []
    for split in splits:
        pairs.extend(load_split(MANIFEST_ROOT / MANIFEST_VERSION, split))
    return sorted(pairs, key=lambda p: p.pair_id)


# --------------------------------------------------------------------------- corpus

_WORKER: dict[str, Any] = {}


def _init_worker(salt: str, fp: FingerprintSettings) -> None:
    configure_logging()
    registry = {t.id: t for t in load_registry(UCI_REGISTRY_PATH).tables}
    _WORKER.update(salt=salt, fp=fp, load=CachedLoader(registry, load_settings().data_cache_dir))


def _group(job: tuple[list[PairRecipe], frozenset[str]]) -> pc.GroupOut:
    pairs, skip = job
    with pc.reuse_value_hashing():
        return pc.build_group(pairs, _WORKER["load"], _WORKER["salt"], _WORKER["fp"], skip)


def build_corpus(workers: int) -> int:
    """Sketch every table of the v3-uci pairs (all splits). Resumable. Returns failures."""
    settings = load_settings()
    fp = chosen_settings(settings)
    pairs = load_pairs(("train", "val", "test"))
    work_dir().mkdir(parents=True, exist_ok=True)
    failed = 0
    with SketchStore(store_path()) as store:
        have = frozenset(store.ids())
        hidden = frozenset(p.b.key() + pc.HIDDEN_SUFFIX for p in pairs if p.edge == "PARENT_OF")
        skip = have | hidden  # hidden-name copies are not used here
        jobs = [
            (g, skip)
            for g in pc.group_pairs(pairs)
            if any(k not in have for p in g for k in (p.a.key(), p.b.key()))
        ]
        log.info("uci_corpus_start", extra={"groups_todo": len(jobs)})
        ctx = get_context("spawn")
        with ctx.Pool(
            workers, initializer=_init_worker, initargs=(settings.index_salt, fp)
        ) as pool:
            for out in pool.imap_unordered(_group, jobs):
                for key, sk in out.sketches.items():
                    store.put(key, sk, out.meta[key])
                failed += len(out.failed)
                log.info("uci_group_done", extra={"base": out.base_id, "failed": len(out.failed)})
    return failed


def sketched_pairs(pairs: Sequence[PairRecipe]) -> list[PairRecipe]:
    with SketchStore(store_path()) as store:
        have = set(store.ids())
    return [p for p in pairs if p.a.key() in have and p.b.key() in have]


# --------------------------------------------------------------------------- train


def train() -> dict[str, Any]:
    seed = load_settings().seed
    pairs = sketched_pairs(load_pairs(TRAIN_SPLITS))
    fs = f4.load_dataset(pairs, features_dir())
    sha = stamp()["git_sha"] or "unknown"
    bundle, oof = tr.train_final(fs.x, fs.edge, fs.labels, fs.groups, code_sha=sha, seed=seed)
    metrics = v4.evaluate_oof(oof, fs, bundle.threshold, v4.shuffle_only_copies(pairs))
    path = bundle_path()
    if path.exists():  # frozen once trained, as the Phase 4 bundle (D-048)
        old = tr.load(path)
        a, b = tr.predict(old, fs.x), tr.predict(bundle, fs.x)
        if old.threshold != bundle.threshold or not all(
            np.array_equal(getattr(a, k), getattr(b, k))
            for k in ("p_related", "p_edge", "p_labels", "p_direction")
        ):
            raise RuntimeError("the retrained UCI model differs from the saved one")
    else:
        path.parent.mkdir(parents=True, exist_ok=True)
        tr.save(bundle, path)
    return {
        "n_pairs": len(pairs),
        "n_bases": len(set(fs.groups)),
        "by_edge": {e: fs.edge.count(e) for e in EDGE_TYPES},
        "threshold": bundle.threshold,
        "bundle_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "cv": metrics,
    }


def uci_test(bundle: tr.Bundle, seed: int) -> dict[str, Any]:
    """The UCI model on its own held-out v3-uci test split (in-domain check)."""
    pairs = sketched_pairs(load_pairs(("test",)))
    fs = f4.load_dataset(pairs, features_dir())
    pred = tr.predict(bundle, fs.x)
    edge = np.array(fs.edge)
    par = edge == "PARENT_OF"
    return {
        "related": tr5.related_block(edge != "UNRELATED", pred.p_related, fs.groups, seed),
        "direction": tr5.direction_block(
            [d for d, k in zip(pred.direction, par, strict=True) if k],
            [g for g, k in zip(fs.groups, par, strict=True) if k],
            seed,
        ),
    }


# --------------------------------------------------------------------------- score


def hand_check_view(scored: dict[p6.Pair, p6.Scored]) -> dict[str, Any] | None:
    """How a model scores the owner's hand-checked edges, if verdicts exist yet."""
    if not p6.HAND_CHECK_YAML.exists():
        return None
    verdicts = hc.load_verdicts()
    if any(v.related is None for v in verdicts):
        return None
    rows = [(v.related, scored.get(p6.pair_key(v.a, v.b))) for v in verdicts]
    called = [(rel, s.p_related >= 0.5) for rel, s in rows if s is not None]
    return {
        "n": len(called),
        "yes_called_related": sum(rel == "yes" and c for rel, c in called),
        "no_called_related": sum(rel == "no" and c for rel, c in called),
        "unsure_called_related": sum(rel == "unsure" and c for rel, c in called),
    }


def score(train_info: dict[str, Any]) -> dict[str, Any]:
    seed = load_settings().seed
    tr5.check_bundle(tr5.bundle_path())
    frozen = tr.load(tr5.bundle_path())
    uci_bundle = tr.load(bundle_path())
    fams = rf.load_families()
    with SketchStore(s6.store_path()) as store:
        sketched = set(store.ids())
        cands = p6.candidates(store, p6.K)
    pairs = {p for p in fams.documented_pairs() if p[0] in sketched and p[1] in sketched}
    pairs |= p6.candidate_pairs(cands)
    cached = p6.read_features(p6.features_path())
    missing = pairs - set(cached)
    if missing:
        raise RuntimeError(f"{len(missing)} pairs lack features; run eval.phase6_real_families")
    rows = {p: cached[p] for p in pairs}
    out: dict[str, Any] = {"uci_model": train_info, "real_families": {}}
    for name, bundle in (("uci_model", uci_bundle), ("frozen_openml_model", frozen)):
        body, scored, _top = p6.score_model(bundle, fams, rows, cands, sketched, seed)
        body["hand_check"] = hand_check_view(scored)
        out["real_families"][name] = body
    out["uci_model"]["uci_test_split"] = uci_test(uci_bundle, seed)
    return out


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("step", choices=["corpus", "features", "train", "score"])
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args(argv)
    configure_logging()
    if args.step == "corpus":
        print("failed pairs:", build_corpus(args.workers))
    elif args.step == "features":
        pairs = sketched_pairs(load_pairs(("train", "val", "test")))
        print("added", f4.build(store_path(), pairs, features_dir(), workers=args.workers))
    elif args.step == "train":
        info = train()
        (work_dir() / "train_info.json").write_text(json.dumps(info, indent=1), encoding="utf-8")
        print({k: v for k, v in info.items() if k != "cv"})
    else:
        info = json.loads((work_dir() / "train_info.json").read_text(encoding="utf-8"))
        write_result(RESULT_NAME, score(info), provenance=stamp())
        print("wrote", RESULT_NAME)


if __name__ == "__main__":
    main()
