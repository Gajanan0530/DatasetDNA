"""The crawl loop end to end on a fake hub: index, graph, dry run, limit, budget, failures,
resume, incremental updates and privacy. Uses the in-memory test ledger; the owner's real
ledger is exercised in ``test_crawler_ledger.py``."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import pytest

from datasetdna.config import Settings, SizeCaps
from datasetdna.crawl import audit
from datasetdna.crawl.crawler import CrawlConfig, Crawler
from datasetdna.crawl.filters import Filters
from datasetdna.graph.storage import GraphStore
from datasetdna.index.store import SketchStore
from tests.fakes.ledger import FakeLedger
from tests.integration.crawl_helpers import SENTINEL, Crash, FakeHub, FakeScorer, hub_tables

SETTINGS = Settings()
FILTERS = Filters(SizeCaps(min_rows=100, max_rows=10_000, min_cols=3, max_cols=50))


class Env:
    def __init__(self, root: Path) -> None:
        self.root = root
        self.tmp = root / "tmp"
        self.tmp.mkdir(parents=True)
        self.ledger = FakeLedger()
        self.store = SketchStore(root / "sketches.sqlite")
        self.graphs = GraphStore(root / "graph.sqlite")
        self.scorer = FakeScorer()

    def crawler(self, hub: FakeHub) -> Crawler:
        return Crawler(
            hub,
            self.ledger,
            self.store,
            self.graphs,
            FILTERS,
            SETTINGS,
            self.scorer,
            tmp_root=self.tmp,
        )

    def close(self) -> None:
        self.graphs.close()
        self.store.close()


@pytest.fixture
def env(tmp_path: Path) -> Iterator[Env]:
    e = Env(tmp_path / "crawl")
    yield e
    e.close()


def cfg(**kw: object) -> CrawlConfig:
    base: dict[str, object] = {"hub": "fake", "limit": 100, "max_bytes": 10**9, "page_size": 2}
    return CrawlConfig(**{**base, **kw})  # type: ignore[arg-type]


def test_crawl_indexes_tables_and_builds_the_graph(env: Env) -> None:
    hub = FakeHub(hub_tables())
    crawler = env.crawler(hub)
    stats = crawler.run(cfg())
    assert stats.fetched_ok == 3 and stats.stop_reason == "exhausted"
    assert env.store.ids() == ["fake:a", "fake:b", "fake:c"]
    meta = env.store.meta("fake:b")
    assert meta["n_rows"] == 200 and meta["licence"] == "CC0" and meta["version"] == "1"
    assert audit.unexpected_meta_keys(env.store) == []
    assert {r.status for r in env.ledger.records.values()} == {"ok"}
    assert stats.bytes_downloaded == sum(r.n_bytes for r in env.ledger.records.values()) > 0
    assert stats.graph_build == 1 and stats.graph["tables"] == 3
    assert env.scorer.calls and ("fake:a", "fake:b") in env.scorer.calls[0]
    assert len(env.graphs.edges()) == stats.pairs_scored
    assert stats.run_id is not None
    assert env.ledger.runs[stats.run_id] == ("fake", True)  # finished
    assert audit.leftover_data_files(env.root) == []


def test_privacy_no_cell_value_reaches_any_written_file(env: Env) -> None:
    crawler = env.crawler(FakeHub(hub_tables()))
    crawler.run(cfg())
    assert any(SENTINEL in n for n in crawler.needles)  # the audit really looked
    files = audit.written_files([env.root])
    assert files and audit.scan_files(files, crawler.needles) == {}
    assert audit.scan_files(files, [SENTINEL]) == {}


def test_dry_run_downloads_and_writes_nothing(tmp_path: Path) -> None:
    hub = FakeHub(hub_tables())
    stats = Crawler(hub, None, None, None, FILTERS, SETTINGS, None, tmp_root=tmp_path).run(
        cfg(dry_run=True)
    )
    assert hub.fetched == [] and stats.planned == 3 and stats.planned_bytes > 0
    assert stats.run_id is None and list(tmp_path.iterdir()) == []


def test_dry_run_respects_the_budget(tmp_path: Path) -> None:
    hub = FakeHub(hub_tables())
    size = len(hub._bytes("a"))
    stats = Crawler(hub, None, None, None, FILTERS, SETTINGS, None).run(
        cfg(dry_run=True, max_bytes=size + 10)
    )
    assert stats.planned == 1 and stats.stop_reason == "budget"


def test_limit_then_resume_from_the_cursor(env: Env) -> None:
    hub = FakeHub(hub_tables())
    first = env.crawler(hub).run(cfg(limit=2))
    assert first.stop_reason == "limit" and hub.fetched == ["a", "b"]
    second = env.crawler(hub).run(cfg(limit=2))
    assert hub.fetched == ["a", "b", "c"] and second.fetched_ok == 1
    assert second.run_id != first.run_id  # the first run finished at its limit
    assert env.store.ids() == ["fake:a", "fake:b", "fake:c"]
    assert second.graph["tables"] == 3
    assert all("fake:c" in p for p in env.scorer.calls[-1])  # only the new pairs scored


def test_budget_stops_before_a_download(env: Env) -> None:
    hub = FakeHub(hub_tables())
    size = len(hub._bytes("a"))
    stats = env.crawler(hub).run(cfg(max_bytes=size + 10))
    assert stats.stop_reason == "budget" and hub.fetched == ["a"]
    assert stats.bytes_downloaded == size


def test_a_failure_is_recorded_by_class_name_and_the_crawl_goes_on(env: Env) -> None:
    hub = FakeHub(hub_tables(), fail_read={"b"})
    stats = env.crawler(hub).run(cfg())
    assert stats.failed == {"ValueError": 1} and stats.fetched_ok == 2
    rec = env.ledger.get("fake", "b")
    assert rec is not None
    assert rec.status == "failed" and rec.reason == "ValueError"  # never the message
    assert audit.leftover_data_files(env.root) == []
    again = env.crawler(FakeHub(hub_tables())).run(cfg())  # failed: retried next time
    assert again.fetched_ok == 1
    assert env.ledger.records[("fake", "b")].status == "ok"


def test_listed_size_skip_is_recorded(env: Env) -> None:
    hub = FakeHub(hub_tables(), listed_rows={"c": 50})
    stats = env.crawler(hub).run(cfg())
    assert stats.skipped == {"too_few_rows": 1} and "c" not in hub.resolved
    assert env.ledger.records[("fake", "c")].reason == "too_few_rows"
    env.crawler(FakeHub(hub_tables(), listed_rows={"c": 50})).run(cfg(from_start=True))
    assert env.ledger.records[("fake", "c")].status == "skipped"  # a decision: not retried


def test_real_shape_is_checked_after_reading(env: Env) -> None:
    tables = hub_tables()
    tables["c"] = tables["c"].iloc[:40]  # the listing said nothing about size
    stats = env.crawler(FakeHub(tables)).run(cfg())
    assert stats.skipped == {"too_few_rows": 1} and "fake:c" not in env.store.ids()


def test_crash_leaves_the_run_open_and_resume_continues(env: Env) -> None:
    hub = FakeHub(hub_tables(), crash_on={"b"})
    with pytest.raises(Crash):
        env.crawler(hub).run(cfg())
    assert audit.leftover_data_files(env.root) == [] and list(env.tmp.iterdir()) == []
    ((run_id, (_, finished)),) = env.ledger.runs.items()
    assert not finished
    hub.crash_on.clear()
    stats = env.crawler(hub).run(cfg())
    assert stats.run_id == run_id  # the same run resumed
    assert hub.fetched == ["a", "b", "c"]  # a was not fetched twice
    assert stats.graph["tables"] == 3


def test_changed_version_is_refetched_and_rescored(env: Env) -> None:
    env.crawler(FakeHub(hub_tables())).run(cfg())
    hub = FakeHub(hub_tables(), versions={"b": "2"})
    stats = env.crawler(hub).run(cfg())  # the lap finds the change without --from-start
    assert hub.fetched == ["b"] and stats.already_done == 2
    assert env.store.meta("fake:b")["version"] == "2"
    assert stats.edges_removed > 0
    assert all("fake:b" in p for p in env.scorer.calls[-1])
    assert stats.graph_build == 2


def test_a_killed_runs_raw_file_is_removed_at_the_next_start(env: Env) -> None:
    left = env.tmp / "datasetdna-crawl-dead" / "openml_9.parquet"  # SIGKILL skips finally
    left.parent.mkdir()
    left.write_bytes(b"PAR1")
    other = env.tmp / "not-ours"
    other.mkdir()
    stats = env.crawler(FakeHub(hub_tables())).run(cfg())
    assert stats.stale_tmp_removed == 1 and not left.parent.exists()
    assert other.exists()  # only our own prefixed folders are touched
    assert audit.leftover_data_files(env.root) == []
