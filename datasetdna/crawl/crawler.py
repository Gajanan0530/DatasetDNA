"""The crawl loop: list → filter → ledger → fetch → sketch → delete → score → graph.

    datasetdna crawl --hub openml --limit 200 --max-mb 500 [--dry-run]

One pass over a hub's listing, from the ledger's cursor:

1. **Filter on the listing** (rows and columns) and ask the ledger whether this version is
   new (`should_fetch`): this one rule gives resume and incremental updates. A run makes
   one lap of the listing: from the saved cursor to the end, then from the start back to
   it, so failed datasets are retried and changed versions are found.
2. **Resolve** (licence, file URL, size) and filter again. A skip is recorded with its
   reason code.
3. **Budget:** stop before a download that would pass ``max_bytes`` for this run.
4. **Dry run** stops here: it counts what would be fetched and writes nothing.
5. **Fetch** into a temporary folder, read, check the real shape, canonicalize, sketch,
   store the sketch with metadata, and delete the raw file in ``finally``.
6. **Graph:** after the pass, score every candidate pair not yet scored (a changed
   version's old verdicts are deleted first), rebuild the graph with the owner's
   `build_dag` and `build_families`, and save it as a new build.

A dataset that fails is recorded ``failed`` with the error's class name only: messages can
quote cell values. The privacy audit (`audit.py`) then checks every file the crawl wrote
against string values seen during the crawl, held in memory only.
"""

from __future__ import annotations

import shutil
import tempfile
import time
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Protocol

import pandas as pd

from datasetdna.canonical.canonicalize import canonicalize
from datasetdna.config import Settings
from datasetdna.crawl.adapters import DatasetMeta, HubAdapter, SkipError
from datasetdna.crawl.audit import collect_needles
from datasetdna.crawl.filters import Filters
from datasetdna.fingerprint.settings import chosen_settings
from datasetdna.fingerprint.table_sketch import TableSketch, sketch_table
from datasetdna.graph import pipeline
from datasetdna.graph.builder import build_dag
from datasetdna.graph.families import build_families
from datasetdna.graph.schema import Edge, Graph
from datasetdna.graph.storage import GraphStore
from datasetdna.index.store import MetaValue, SketchStore
from datasetdna.logging import get_logger

log = get_logger(__name__)

Pair = tuple[str, str]
Scorer = Callable[[Mapping[str, TableSketch], Sequence[Pair]], list[Edge]]


class LedgerLike(Protocol):
    """The parts of the owner's `crawl/checkpoint.Ledger` the crawler uses (contract v1.0)."""

    def start_run(self, hub: str) -> int: ...

    def finish_run(self, run_id: int) -> None: ...

    def record(
        self,
        run_id: int,
        dataset_id: str,
        version: str,
        status: str,
        *,
        reason: str = "",
        n_bytes: int = 0,
        sha256: str | None = None,
        cursor: str | None = None,
    ) -> Any: ...

    def get(self, hub: str, dataset_id: str) -> Any: ...

    def should_fetch(self, hub: str, dataset_id: str, version: str) -> bool: ...

    def cursor(self, hub: str) -> str | None: ...

    def bytes_downloaded(self, run_id: int) -> int: ...


TMP_PREFIX = "datasetdna-crawl-"


def remove_stale_tmp(root: Path | None) -> int:
    """Delete temp folders a killed run left behind (``finally`` cannot run on SIGKILL).

    Only our own prefixed folders under the crawl's own ``tmp_root`` are touched; with no
    ``tmp_root`` (tests, dry runs) nothing is removed. Returns the number of folders.
    """
    if root is None or not root.is_dir():
        return 0
    stale = [d for d in root.iterdir() if d.is_dir() and d.name.startswith(TMP_PREFIX)]
    for d in stale:
        shutil.rmtree(d, ignore_errors=True)
    return len(stale)


@dataclass(frozen=True)
class CrawlConfig:
    hub: str
    limit: int
    max_bytes: int
    dry_run: bool = False
    from_start: bool = False  # ignore the saved cursor; the ledger still skips done versions
    page_size: int = 100
    k: int = pipeline.K
    audit_tables: int = 1_000_000  # collect privacy-audit needles from this many tables


@dataclass
class CrawlStats:
    hub: str
    dry_run: bool
    run_id: int | None = None
    listed: int = 0
    already_done: int = 0
    skipped: Counter[str] = field(default_factory=Counter)
    failed: Counter[str] = field(default_factory=Counter)
    fetched_ok: int = 0
    planned: int = 0  # dry run: datasets that would be downloaded
    planned_bytes: int = 0  # dry run: their known sizes
    planned_unknown_size: int = 0
    bytes_downloaded: int = 0
    stop_reason: str = ""  # limit | budget | exhausted
    stale_tmp_removed: int = 0  # temp folders a killed run left behind
    new_tables: list[str] = field(default_factory=list)
    pairs_scored: int = 0
    edges_removed: int = 0
    graph_build: int | None = None
    graph: dict[str, int] = field(default_factory=dict)
    seconds: float = 0.0

    def to_json(self) -> dict[str, Any]:
        out = asdict(self)
        out["skipped"] = dict(sorted(self.skipped.items()))
        out["failed"] = dict(sorted(self.failed.items()))
        out["new_tables"] = len(self.new_tables)
        return out


def sketch_frame(df: pd.DataFrame, settings: Settings) -> TableSketch:
    return sketch_table(
        canonicalize(df), salt=settings.index_salt, settings=chosen_settings(settings)
    )


def table_meta(meta: DatasetMeta, n_rows: int, n_cols: int) -> dict[str, MetaValue]:
    """What the sketch store keeps beside a sketch. Metadata only."""
    return {
        "hub": meta.hub,
        "name": meta.name,
        "version": meta.version,
        "licence": meta.licence,
        "publishable": meta.publishable,
        "source_url": meta.page_url,
        "n_rows": n_rows,
        "n_cols": n_cols,
        "upload_date": meta.upload_date.isoformat() if meta.upload_date else None,
        "date_year_only": meta.date_year_only,
    }


class Crawler:
    def __init__(
        self,
        adapter: HubAdapter,
        ledger: LedgerLike | None,
        store: SketchStore | None,
        graphs: GraphStore | None,
        filters: Filters,
        settings: Settings,
        scorer: Scorer | None,
        *,
        tmp_root: Path | None = None,
    ) -> None:
        self.adapter = adapter
        self.ledger = ledger
        self.store = store
        self.graphs = graphs
        self.filters = filters
        self.settings = settings
        self.scorer = scorer
        self.tmp_root = tmp_root
        self.needles: set[str] = set()  # privacy-audit strings, in memory only

    # ------------------------------------------------------------------ the pass

    def run(self, cfg: CrawlConfig) -> CrawlStats:
        start = time.perf_counter()
        hub = self.adapter.hub
        stats = CrawlStats(hub=hub, dry_run=cfg.dry_run)
        if not cfg.dry_run and (self.ledger is None or self.store is None):
            raise ValueError("a real crawl needs a ledger and a sketch store")
        led = self.ledger
        run_id = None if cfg.dry_run or led is None else led.start_run(hub)
        stats.run_id = run_id
        cursor = None if cfg.from_start or led is None else led.cursor(hub)
        # One lap per run: from the saved cursor (a crash or a limit resumes there) to the
        # end, then from the start back to it, so failures and changed versions earlier in
        # the listing are seen too. The ledger skips every version already done.
        started_at, wrapped = cursor, False
        if not cfg.dry_run:
            stats.stale_tmp_removed = remove_stale_tmp(self.tmp_root)
        tmp = Path(tempfile.mkdtemp(prefix=TMP_PREFIX, dir=self.tmp_root))
        changed: set[str] = set()
        try:
            while True:
                page = self.adapter.list_page(cursor, cfg.page_size)
                for meta in page.items:
                    if self._done(stats, cfg):
                        break
                    self._one(meta, cursor, run_id, cfg, stats, tmp, changed)
                if stats.stop_reason:
                    break
                if self._done(stats, cfg):
                    break
                nxt = page.next_cursor
                if nxt is None and started_at is not None and not wrapped:
                    wrapped = True  # one full lap: back to the start of the listing
                    nxt = None
                elif nxt is None or (wrapped and nxt == started_at):
                    stats.stop_reason = "exhausted"
                    break
                cursor = nxt
        finally:
            shutil.rmtree(tmp, ignore_errors=True)
        if run_id is not None and led is not None:
            stats.bytes_downloaded = led.bytes_downloaded(run_id)
            if stats.new_tables:
                self._update_graph(stats, cfg, changed)
            led.finish_run(run_id)
        stats.seconds = round(time.perf_counter() - start, 1)
        log.info(
            "crawl_done", extra={"hub": hub, "ok": stats.fetched_ok, "stop": stats.stop_reason}
        )
        return stats

    def _done(self, stats: CrawlStats, cfg: CrawlConfig) -> bool:
        attempted = stats.planned if cfg.dry_run else stats.fetched_ok + sum(stats.failed.values())
        if attempted >= cfg.limit:
            stats.stop_reason = stats.stop_reason or "limit"
            return True
        return bool(stats.stop_reason)

    def _skip(
        self,
        meta: DatasetMeta,
        code: str,
        cursor: str | None,
        run_id: int | None,
        stats: CrawlStats,
    ) -> None:
        stats.skipped[code] += 1
        if run_id is not None and self.ledger is not None:
            self.ledger.record(
                run_id, meta.dataset_id, meta.version or "?", "skipped", reason=code, cursor=cursor
            )

    def _one(
        self,
        meta: DatasetMeta,
        cursor: str | None,
        run_id: int | None,
        cfg: CrawlConfig,
        stats: CrawlStats,
        tmp: Path,
        changed: set[str],
    ) -> None:
        led = self.ledger
        stats.listed += 1
        reason = self.filters.listed(meta)
        if reason:
            self._skip(meta, reason, cursor, run_id, stats)
            return
        if (
            meta.version
            and led is not None
            and not led.should_fetch(meta.hub, meta.dataset_id, meta.version)
        ):
            stats.already_done += 1
            return
        try:
            meta = self.adapter.resolve(meta)
        except SkipError as e:
            self._skip(meta, e.code, cursor, run_id, stats)
            return
        if led is not None and not led.should_fetch(meta.hub, meta.dataset_id, meta.version):
            stats.already_done += 1
            return
        reason = self.filters.resolved(meta)
        if reason:
            self._skip(meta, reason, cursor, run_id, stats)
            return
        if cfg.dry_run:
            stats.planned += 1
            if meta.n_bytes is None:
                stats.planned_unknown_size += 1
            else:
                stats.planned_bytes += meta.n_bytes
            if stats.planned_bytes > cfg.max_bytes:
                stats.planned -= 1
                stats.planned_bytes -= meta.n_bytes or 0
                stats.stop_reason = "budget"
            return
        assert run_id is not None and led is not None and self.store is not None
        so_far = led.bytes_downloaded(run_id)
        if so_far + (meta.n_bytes or 0) > cfg.max_bytes:
            stats.stop_reason = "budget"
            return
        self._fetch(meta, cursor, run_id, cfg, stats, tmp, changed)

    def _fetch(
        self,
        meta: DatasetMeta,
        cursor: str | None,
        run_id: int,
        cfg: CrawlConfig,
        stats: CrawlStats,
        tmp: Path,
        changed: set[str],
    ) -> None:
        assert self.ledger is not None and self.store is not None
        path = tmp / f"{meta.hub}_{meta.dataset_id}.{meta.file_format}"
        n_bytes, sha = 0, None
        try:
            n_bytes, sha = self.adapter.fetch(meta, path)
            df = self.adapter.read(meta, path)
            reason = self.filters.shape(int(df.shape[0]), int(df.shape[1]))
            if reason:
                self.ledger.record(
                    run_id,
                    meta.dataset_id,
                    meta.version,
                    "skipped",
                    reason=reason,
                    n_bytes=n_bytes,
                    sha256=sha,
                    cursor=cursor,
                )
                stats.skipped[reason] += 1
                return
            if len(stats.new_tables) < cfg.audit_tables:
                self.needles |= collect_needles(df, extra_names=(meta.name, meta.dataset_id))
            n_rows, n_cols = int(df.shape[0]), int(df.shape[1])
            sketch = sketch_frame(df, self.settings)
            del df
            old = self.ledger.get(meta.hub, meta.dataset_id)
            if old is not None and old.status == "ok" and old.version != meta.version:
                changed.add(meta.table_id)
            self.store.put(meta.table_id, sketch, table_meta(meta, n_rows, n_cols))
            self.ledger.record(
                run_id,
                meta.dataset_id,
                meta.version,
                "ok",
                n_bytes=n_bytes,
                sha256=sha,
                cursor=cursor,
            )
            stats.fetched_ok += 1
            stats.new_tables.append(meta.table_id)
        except SkipError as e:
            self.ledger.record(
                run_id,
                meta.dataset_id,
                meta.version,
                "skipped",
                reason=e.code,
                n_bytes=n_bytes,
                sha256=sha,
                cursor=cursor,
            )
            stats.skipped[e.code] += 1
        except Exception as e:  # one bad table must not stop the crawl
            code = type(e).__name__  # never the message: it can quote a cell value
            self.ledger.record(
                run_id,
                meta.dataset_id,
                meta.version,
                "failed",
                reason=code,
                n_bytes=n_bytes,
                sha256=sha,
                cursor=cursor,
            )
            stats.failed[code] += 1
            log.warning("crawl_failed", extra={"table": meta.table_id, "error": code})
        finally:
            path.unlink(missing_ok=True)
            path.with_suffix(path.suffix + ".part").unlink(missing_ok=True)

    # ------------------------------------------------------------------ the graph

    def _update_graph(self, stats: CrawlStats, cfg: CrawlConfig, changed: set[str]) -> None:
        if self.graphs is None or self.scorer is None or self.store is None:
            return
        for tid in sorted(changed):
            stats.edges_removed += self.graphs.delete_edges_of(tid)
        scored = {pipeline.pair_key(e.a, e.b) for e in self.graphs.edges()}
        todo = [p for p in pipeline.candidate_pairs(self.store, cfg.k) if p not in scored]
        ids = sorted({t for p in todo for t in p})
        sketches = {t: self.store.get(t) for t in ids}
        edges = self.scorer(sketches, todo) if todo else []
        self.graphs.put_edges(edges)
        stats.pairs_scored = len(todo)
        graph = build_graph(self.store, self.graphs.edges())
        stats.graph_build = self.graphs.save_graph(graph)
        stats.graph = graph_shape(graph)


def build_graph(store: SketchStore, edges: Sequence[Edge]) -> Graph:
    nodes = pipeline.nodes_from_store(store)
    known = {n.id for n in nodes}
    kept = [e for e in edges if e.a in known and e.b in known]
    dag = build_dag(nodes, kept)
    return Graph.combine(dag, build_families(dag))


def graph_shape(graph: Graph) -> dict[str, int]:
    multi = [f for f in graph.families if len(f.members) > 1]
    return {
        "tables": len(graph.nodes),
        "arrows": len(graph.parents),
        "undirected": len(graph.undirected),
        "families_with_2_or_more": len(multi),
        "clear_roots_among_them": sum(f.has_clear_root for f in multi),
        "siblings": len(graph.siblings),
    }
