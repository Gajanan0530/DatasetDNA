"""Phase 6: sketch the real-family index (the 165 benchmark bases plus every family member).

    uv run python -m eval.phase6_sketch            # resumable: tables already sketched are kept

- Benchmark bases are read from the local Parquet cache (D-004), as in Phase 3.
- Family members that are not bases are downloaded one at a time (OpenML Parquet, or a
  UCI CSV whose page shows an open licence), sketched, and the raw file is deleted at once,
  also when sketching fails (privacy rule, D-057).
- Every table is sketched whole, with the chosen fingerprint settings and the index salt.
- Metadata (no cell values) goes to ``benchmark/real_family_tables.yaml``; sketches go to
  ``data/cache/experiments/phase6/sketches.sqlite`` (gitignored).
"""

from __future__ import annotations

import argparse
import hashlib
import time
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass
from multiprocessing import get_context
from pathlib import Path
from typing import Any

import pandas as pd
import yaml

from benchmark import real_families as rf
from benchmark.base_tables import (
    BaseTable,
    cache_path,
    has_parquet_footer,
    is_publishable,
    load_registry,
)
from benchmark.generate import ROOT_MAX_ROWS, GenConfig, normalize_frame, root_ref
from benchmark.openml_source import HttpClient
from benchmark.openml_source import describe as openml_describe
from benchmark.recipes import materialize_root
from datasetdna.canonical.canonicalize import canonicalize
from datasetdna.collectors import uci
from datasetdna.config import Settings, load_settings
from datasetdna.fingerprint.settings import chosen_settings
from datasetdna.fingerprint.table_sketch import TableSketch, sketch_table
from datasetdna.index.store import MetaValue, SketchStore
from datasetdna.logging import configure_logging, get_logger
from eval import phase3_corpus as pc

log = get_logger(__name__)
TABLES_PATH = Path(rf.__file__).with_name("real_family_tables.yaml")


def work_dir() -> Path:
    return pc.corpus_dir().parent / "phase6"


def store_path() -> Path:
    return work_dir() / "sketches.sqlite"


@dataclass
class TableInfo:
    """What is recorded about one table. Metadata only."""

    id: str
    hub: str
    name: str
    licence: str
    publishable: bool
    source_url: str
    status: str = "pending"  # ok | skipped
    reason: str = ""
    n_rows: int | None = None
    n_cols: int | None = None
    sha256: str | None = None
    family: str | None = None
    base_split: str | None = None
    source_rows: int | None = None  # rows of the source table (bases: before root sampling)


# --------------------------------------------------------------------------- reading


def sha256_of(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_member(info: TableInfo, path: Path, settings: Settings) -> pd.DataFrame:
    caps = settings.size_caps
    if info.hub == "uci":
        df = uci.read_csv(
            path, min_rows=caps.min_rows, max_rows=caps.max_rows, max_cols=caps.max_cols
        )
    else:
        df = pd.read_parquet(path)
    return normalize_frame(df)


def sketch_frame(df: pd.DataFrame, settings: Settings) -> tuple[TableSketch, float]:
    start = time.perf_counter()
    sk = sketch_table(
        canonicalize(df), salt=settings.index_salt, settings=chosen_settings(settings)
    )
    return sk, time.perf_counter() - start


def store_sketch(
    store: SketchStore, info: TableInfo, sk: TableSketch, shape: tuple[int, int], secs: float
) -> None:
    info.n_rows, info.n_cols = shape
    meta: dict[str, MetaValue] = {
        "hub": info.hub,
        "name": info.name,
        "family": info.family or "",
        "n_rows": info.n_rows,
        "n_cols": info.n_cols,
        "sketch_seconds": round(secs, 3),
        "root_sampled": info.n_rows < info.source_rows if info.source_rows else False,
    }
    store.put(info.id, sk, meta)


def sketch_and_store(
    store: SketchStore, info: TableInfo, df: pd.DataFrame, settings: Settings
) -> None:
    info.source_rows = int(df.shape[0])  # members are always sketched whole
    with pc.reuse_value_hashing():  # memoizes value hashes only; same sketch
        sk, secs = sketch_frame(df, settings)
    store_sketch(store, info, sk, (int(df.shape[0]), int(df.shape[1])), secs)


def base_frame(table: BaseTable, path: Path, seed: int) -> pd.DataFrame:
    """A base table as the benchmark used it: tables over ROOT_MAX_ROWS are the same
    seeded sample that was the root of their synthetic family (benchmark/generate.py)."""
    ref = root_ref(table, GenConfig(seed=seed))
    return materialize_root(ref, lambda _id: normalize_frame(pd.read_parquet(path)))


def _sketch_base(
    job: tuple[BaseTable, str, bool],
) -> tuple[str, TableSketch, tuple[int, int], float]:
    """Worker: read one cached base table (its root sample if large, unless ``whole``)."""
    table, path, whole = job
    settings = load_settings()
    if whole:
        df = normalize_frame(pd.read_parquet(path))
    else:
        df = base_frame(table, Path(path), settings.seed)
    with pc.reuse_value_hashing():  # memoizes value hashes only; same sketch
        sk, secs = sketch_frame(df, settings)
    return table.id, sk, (int(df.shape[0]), int(df.shape[1])), secs


def fetch_sketch_delete(
    store: SketchStore,
    info: TableInfo,
    url: str,
    client: HttpClient,
    settings: Settings,
    raw_dir: Path,
) -> None:
    """Download one member, sketch it, and delete the raw file whatever happens."""
    suffix = ".csv" if info.hub == "uci" else ".parquet"
    path = raw_dir / f"{info.id.replace(':', '_')}{suffix}"
    try:
        client.download(url, path)
        info.sha256 = sha256_of(path)
        df = read_member(info, path, settings)
        sketch_and_store(store, info, df, settings)
        info.status = "ok"
    finally:
        path.unlink(missing_ok=True)
        path.with_suffix(path.suffix + ".part").unlink(missing_ok=True)


# --------------------------------------------------------------------------- planning


def base_info(t: BaseTable, family: str | None, split: str | None) -> TableInfo:
    return TableInfo(
        id=t.id,
        hub=t.hub,
        name=t.name,
        licence=t.licence,
        publishable=t.publishable,
        source_url=f"https://www.openml.org/d/{t.hub_id}",
        sha256=t.sha256,
        family=family,
        base_split=split,
        source_rows=t.n_rows,
    )


def openml_member(client: HttpClient, member: str, family: str) -> tuple[TableInfo, str]:
    did = int(member.split(":")[1])
    d = openml_describe(client, did)
    url = d.get("parquet_url")
    info = TableInfo(
        id=member,
        hub="openml",
        name=str(d.get("name")),
        licence=str(d.get("licence") or ""),
        publishable=is_publishable(str(d.get("licence") or "")),
        source_url=f"https://www.openml.org/d/{did}",
        family=family,
    )
    if not url:
        raise uci.UciSkipError(f"{member}: no Parquet file")
    return info, str(url)


def uci_member(client: HttpClient, member: str, family: str | None) -> tuple[TableInfo, str]:
    uid = int(member.split(":")[1])
    meta = uci.describe(client, uid)
    lic = uci.licence(client, uid) or "unknown"
    info = TableInfo(
        id=member,
        hub="uci",
        name=meta.name,
        licence=lic,
        publishable=lic in uci.OPEN_LICENCES,
        source_url=meta.page_url,
        family=family,
    )
    if lic not in uci.OPEN_LICENCES:
        raise uci.UciSkipError(f"{member}: licence {lic!r} is not open")
    if not meta.data_url:
        raise uci.UciSkipError(f"{member}: UCI serves no CSV")
    return info, meta.data_url


def save_tables(infos: Sequence[TableInfo], path: Path = TABLES_PATH) -> None:
    body = {
        "note": (
            "Phase 6 real-family tables: metadata only, no cell values. "
            "Generated by eval/phase6_sketch.py. Raw files were deleted after sketching."
        ),
        "tables": [asdict(i) for i in sorted(infos, key=lambda i: i.id)],
    }
    path.write_text(yaml.safe_dump(body, sort_keys=False, width=100), encoding="utf-8")


def load_tables(path: Path = TABLES_PATH) -> dict[str, TableInfo]:
    if not path.exists():
        return {}
    body: dict[str, Any] = yaml.safe_load(path.read_text(encoding="utf-8"))
    return {t["id"]: TableInfo(**t) for t in body.get("tables", [])}


# --------------------------------------------------------------------------- run


def run(
    client: HttpClient | None = None, limit: int | None = None, workers: int = 3
) -> list[TableInfo]:
    settings = load_settings()
    client = client or HttpClient(min_interval=1.0)
    fams = rf.load_families()
    family_of = fams.family_of()
    split = rf.load_base_split()
    registry = {t.id: t for t in load_registry().tables}
    previous = load_tables()
    raw_dir = work_dir() / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    infos: list[TableInfo] = []

    todo_members = [m for m in fams.members() if m not in registry]
    if limit is not None:
        todo_members = todo_members[:limit]

    with SketchStore(store_path()) as store:
        have = set(store.ids())
        bases = {
            tid: base_info(t, family_of.get(tid), split.get(tid)) for tid, t in registry.items()
        }
        # OpenML's own copies of two bases are truncated (docs/NEGATIVE_RESULTS.md); the
        # benchmark skipped them, and so does this index.
        broken = {
            tid
            for tid, t in registry.items()
            if not has_parquet_footer(cache_path(t, settings.data_cache_dir))
        }
        # Family members are sketched whole; other bases over ROOT_MAX_ROWS as their root.
        # An entry made the other way by an earlier version of this script is redone.
        for tid, t in registry.items():
            if tid in have and t.n_rows > ROOT_MAX_ROWS:
                sampled = bool(store.meta(tid).get("root_sampled"))
                if sampled == (tid in family_of):
                    store.delete(tid)
                    have.discard(tid)
        jobs = [
            (t, str(cache_path(t, settings.data_cache_dir)), tid in family_of)
            for tid, t in sorted(registry.items())
            if tid not in have and tid not in broken
        ]
        with get_context("spawn").Pool(workers) as pool:
            for tid, sk, shape, secs in pool.imap_unordered(_sketch_base, jobs):
                store_sketch(store, bases[tid], sk, shape, secs)
                log.info("base_sketched", extra={"id": tid, "seconds": round(secs, 1)})
        for tid, info in sorted(bases.items()):
            if tid in broken:
                info.status, info.reason = "skipped", "truncated Parquet file on OpenML"
                infos.append(info)
                continue
            meta = store.meta(tid)
            info.n_rows, info.n_cols = int(str(meta["n_rows"])), int(str(meta["n_cols"]))
            info.status = "ok"
            infos.append(info)

        for member in todo_members:
            if member in have and member in previous and previous[member].status == "ok":
                infos.append(previous[member])
                continue
            plan: Callable[[HttpClient, str, str], tuple[TableInfo, str]]
            plan = uci_member if member.startswith("uci:") else openml_member
            try:
                info, url = plan(client, member, family_of[member])
                fetch_sketch_delete(store, info, url, client, settings, raw_dir)
                log.info("member_sketched", extra={"id": member, "rows": info.n_rows})
            except Exception as exc:  # recorded and counted, never silently dropped
                info = previous.get(member) or TableInfo(
                    id=member, hub=member.split(":")[0], name="", licence="",
                    publishable=False, source_url="", family=family_of[member],
                )  # fmt: skip
                info.status, info.reason = "skipped", repr(exc)[:300]
                log.warning("member_skipped", extra={"id": member, "err": info.reason})
            infos.append(info)
    leftovers = list(raw_dir.iterdir())
    if leftovers:
        raise RuntimeError(f"raw files left after sketching: {leftovers}")
    save_tables([i for i in infos if i.id in family_of or i.id in registry])
    return infos


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--limit", type=int, default=None, help="pilot on a few members")
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args(argv)
    configure_logging()
    infos = run(limit=args.limit, workers=args.workers)
    ok = sum(i.status == "ok" for i in infos)
    print(f"sketched {ok} of {len(infos)} tables; skipped {len(infos) - ok}")


if __name__ == "__main__":
    main()
