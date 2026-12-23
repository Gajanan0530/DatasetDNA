"""Phase 5: sketch the frozen test split's tables, and compute their pair features.

This prepares the single test run (`eval/phase5_test_run.py`); it scores nothing.
It reuses the Phase 3 corpus builder (`eval/phase3_corpus.py`) with the same salt and
fingerprint settings, but writes to its own store, `data/cache/experiments/
phase5_test/sketches.sqlite` (gitignored), so the train+val corpus stays as it was.
Hidden-name copies are not made: the test run does not use them. Then the Phase 4
feature harness (`eval/phase4_features.py`) computes the owner's 51 pair features
into `data/cache/experiments/phase5_test/features/`.

Before anything, the test manifest's SHA-256 is checked against
`benchmark/manifests/v2/TEST_FROZEN.sha256`.
"""

from __future__ import annotations

import argparse
import hashlib
from collections.abc import Sequence
from multiprocessing import get_context
from pathlib import Path

from benchmark.manifest import MANIFEST_ROOT, load_split
from benchmark.recipes import PairRecipe
from datasetdna.config import load_settings
from datasetdna.fingerprint.settings import chosen_settings
from datasetdna.index.store import SketchStore
from datasetdna.logging import configure_logging, get_logger
from eval import phase3_corpus as pc
from eval import phase4_features as f4

log = get_logger(__name__)
SPLIT = "test"


def manifest_dir() -> Path:
    return MANIFEST_ROOT / pc.MANIFEST_VERSION


def frozen_hash(directory: Path | None = None) -> str:
    """The hash recorded when the test split was frozen (Phase 1)."""
    d = directory or manifest_dir()
    return (d / "TEST_FROZEN.sha256").read_text(encoding="utf-8").split()[0]


def check_frozen(directory: Path | None = None) -> str:
    """Raise unless the test manifest still has its frozen hash. Returns the hash."""
    d = directory or manifest_dir()
    got = hashlib.sha256((d / f"{SPLIT}.jsonl").read_bytes()).hexdigest()
    want = frozen_hash(d)
    if got != want:
        raise RuntimeError(f"test manifest hash {got[:12]}… differs from frozen {want[:12]}…")
    return got


def load_test_pairs() -> list[PairRecipe]:
    check_frozen()
    return sorted(load_split(manifest_dir(), SPLIT), key=lambda p: p.pair_id)


def work_dir() -> Path:
    return pc.corpus_dir().parent / "phase5_test"


def store_path() -> Path:
    return work_dir() / "sketches.sqlite"


def features_dir() -> Path:
    return work_dir() / "features"


def hidden_keys(pairs: Sequence[PairRecipe]) -> frozenset[str]:
    """Keys of hidden-name copies the builder would make; listed so it skips them."""
    return frozenset(p.b.key() + pc.HIDDEN_SUFFIX for p in pairs if p.edge == "PARENT_OF")


def sketch_tables(pairs: Sequence[PairRecipe], workers: int) -> None:
    settings = load_settings()
    fp = chosen_settings(settings)
    work_dir().mkdir(parents=True, exist_ok=True)
    with SketchStore(store_path()) as store:
        have = frozenset(store.ids())
        skip = have | hidden_keys(pairs)
        groups = [
            g
            for g in pc.group_pairs(list(pairs))
            if any(k not in have for p in g for k in (p.a.key(), p.b.key()))
        ]
        log.info("test_corpus_start", extra={"groups_todo": len(groups)})
        jobs = [(g, skip) for g in groups]

        def save(out: pc.GroupOut) -> None:
            for key, sk in out.sketches.items():
                store.put(key, sk, out.meta[key])
            if out.failed:
                log.warning("test_pairs_failed", extra={"n": len(out.failed)})

        if workers <= 1:
            pc._init_worker(settings.index_salt, fp)
            for job in jobs:
                save(pc._run(job))
            return
        ctx = get_context("spawn")
        with ctx.Pool(
            workers, initializer=pc._init_worker, initargs=(settings.index_salt, fp)
        ) as pool:
            for i, out in enumerate(pool.imap_unordered(pc._run, jobs), 1):
                save(out)
                log.info("test_group_done", extra={"i": i, "of": len(jobs)})


def missing(pairs: Sequence[PairRecipe]) -> list[str]:
    with SketchStore(store_path()) as store:
        have = set(store.ids())
    return [p.pair_id for p in pairs if p.a.key() not in have or p.b.key() not in have]


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0] if __doc__ else None)
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args(argv)
    configure_logging()
    pairs = load_test_pairs()
    sketch_tables(pairs, args.workers)
    lost = missing(pairs)
    if lost:
        raise SystemExit(f"{len(lost)} test pairs have no sketches; see the log")
    f4.build(store_path(), pairs, features_dir(), workers=args.workers)
    f4.load_dataset(pairs, features_dir())  # raises if any row is missing
    log.info("test_corpus_done", extra={"pairs": len(pairs)})


if __name__ == "__main__":
    main()
