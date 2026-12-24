"""The privacy recheck on a fake-hub crawl: it re-downloads, finds a planted leak, and
leaves no raw file. No network."""

from __future__ import annotations

import sqlite3
from pathlib import Path

from datasetdna.config import Settings, SizeCaps
from datasetdna.crawl import audit
from datasetdna.crawl.crawler import CrawlConfig, Crawler
from datasetdna.crawl.filters import Filters
from datasetdna.graph.storage import GraphStore
from datasetdna.index.store import SketchStore
from eval import privacy_recheck as pr
from tests.fakes.ledger import FakeLedger
from tests.integration.crawl_helpers import SENTINEL, FakeHub, FakeScorer, hub_tables

CAPS = SizeCaps(min_rows=100, max_rows=10_000, min_cols=3, max_cols=50)


def crawl(folder: Path) -> FakeHub:
    folder.mkdir()
    led = FakeLedger()
    hub = FakeHub(hub_tables())
    with SketchStore(folder / "sketches.sqlite") as s, GraphStore(folder / "graph.sqlite") as g:
        Crawler(hub, led, s, g, Filters(CAPS), Settings(), FakeScorer()).run(
            CrawlConfig(hub="fake", limit=10, max_bytes=10**9)
        )
    con = sqlite3.connect(folder / "ledger.sqlite")  # the contract's datasets table
    con.execute(
        "CREATE TABLE datasets (hub TEXT, dataset_id TEXT, version TEXT, status TEXT, "
        "n_bytes INTEGER, sha256 TEXT)"
    )
    con.executemany(
        "INSERT INTO datasets VALUES (?, ?, ?, ?, ?, ?)",
        [
            (r.hub, r.dataset_id, r.version, r.status, r.n_bytes, r.sha256)
            for r in led.records.values()
        ],
    )
    con.commit()
    con.close()
    return FakeHub(hub_tables())


def test_sample_is_seeded_and_fits_the_budget() -> None:
    sizes = {str(i): 10 for i in range(50)}
    a = pr.sample(sizes, 5, 1000)
    assert a == pr.sample(sizes, 5, 1000) and len(a) == 5
    assert len(pr.sample(sizes, 20, 35)) == 3  # 3 x 10 bytes fit in 35


def test_a_clean_crawl_passes(tmp_path: Path) -> None:
    hub = crawl(tmp_path / "c")
    out = pr.run(tmp_path / "c", hub, "fake", 20, 10**9)
    assert out["pass"] and out["tables_rechecked"] == 3 and out["values_checked"] > 0
    assert all(t["same_file"] for t in out["tables"])
    assert out["leftover_data_files"] == 0 and hub.fetched == ["a", "b", "c"]


def test_a_planted_leak_is_found(tmp_path: Path) -> None:
    hub = crawl(tmp_path / "c")
    (tmp_path / "c" / "crawl.log").write_text(f"oops {SENTINEL}-2\n", encoding="utf-8")
    out = pr.run(tmp_path / "c", hub, "fake", 20, 10**9)
    assert not out["pass"] and out["files_with_hits"] == 1


def test_a_value_inside_a_stored_name_is_explained_not_a_hit() -> None:
    search, explained = audit.split_explained(
        {"normal", "Normal", "SENTINEL-x"}, {"static_normal", "openml:7"}
    )
    assert explained == {"normal", "Normal"} and search == {"SENTINEL-x"}
