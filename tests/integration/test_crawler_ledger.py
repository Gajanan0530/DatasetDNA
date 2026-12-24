"""The crawler on the owner's real SQLite ledger: a crash, a new process, and resume.
Skipped until ``datasetdna/crawl/checkpoint.py`` exists (``make test-owner`` runs it)."""

from __future__ import annotations

from pathlib import Path

import pytest

from datasetdna.config import Settings, SizeCaps
from datasetdna.crawl.crawler import CrawlConfig, Crawler, CrawlStats
from datasetdna.crawl.filters import Filters
from datasetdna.graph.storage import GraphStore
from datasetdna.index.store import SketchStore
from tests.integration.crawl_helpers import Crash, FakeHub, FakeScorer, hub_tables
from tests.owner import import_owner_module

pytestmark = pytest.mark.owner_pending
ck = import_owner_module("datasetdna.crawl.checkpoint")

FILTERS = Filters(SizeCaps(min_rows=100, max_rows=10_000, min_cols=3, max_cols=50))
CFG = CrawlConfig(hub="fake", limit=100, max_bytes=10**9, page_size=2)


def crawl(root: Path, hub: FakeHub) -> CrawlStats:
    with (
        ck.Ledger(root / "ledger.sqlite") as led,
        SketchStore(root / "sketches.sqlite") as store,
        GraphStore(root / "graph.sqlite") as graphs,
    ):
        return Crawler(hub, led, store, graphs, FILTERS, Settings(), FakeScorer()).run(CFG)


def test_crash_then_resume_on_the_real_ledger(tmp_path: Path) -> None:
    hub = FakeHub(hub_tables(), crash_on={"c"})
    with pytest.raises(Crash):
        crawl(tmp_path, hub)
    hub.crash_on.clear()
    stats = crawl(tmp_path, hub)  # a fresh ledger object on the same file
    assert hub.fetched == ["a", "b", "c"]  # nothing fetched twice
    with ck.Ledger(tmp_path / "ledger.sqlite") as led:
        assert led.counts("fake") == {"ok": 3, "skipped": 0, "failed": 0}
        run = stats.run_id
        assert led.bytes_downloaded(run) > 0
        assert led.start_run("fake") != run  # the resumed run finished
    with SketchStore(tmp_path / "sketches.sqlite") as store:
        assert store.ids() == ["fake:a", "fake:b", "fake:c"]
