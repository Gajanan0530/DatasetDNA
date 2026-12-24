"""The related-pairs listing on a fake-hub crawl. No network."""

from __future__ import annotations

from pathlib import Path

from datasetdna.config import Settings, SizeCaps
from datasetdna.crawl.crawler import CrawlConfig, Crawler
from datasetdna.crawl.filters import Filters
from datasetdna.graph.storage import GraphStore
from datasetdna.index.store import SketchStore
from eval import phase8_related_pairs as rp
from tests.fakes.ledger import FakeLedger
from tests.integration.crawl_helpers import FakeHub, FakeScorer, hub_tables


def test_lists_related_pairs_by_name(tmp_path: Path) -> None:
    caps = SizeCaps(min_rows=100, max_rows=10_000, min_cols=3, max_cols=50)
    with SketchStore(tmp_path / "sketches.sqlite") as s, GraphStore(tmp_path / "graph.sqlite") as g:
        Crawler(
            FakeHub(hub_tables()), FakeLedger(), s, g, Filters(caps), Settings(), FakeScorer()
        ).run(CrawlConfig(hub="fake", limit=10, max_bytes=10**9))
    out = rp.run(tmp_path)
    assert out["tables"] == 3 and out["pairs_scored"] == len(out["related"]) > 0
    first = out["related"][0]
    assert first["a_name"].startswith("table ") and first["type"] == "PARENT_OF"
    assert set(first) == {
        "a",
        "a_name",
        "b",
        "b_name",
        "type",
        "direction",
        "p_related",
        "p_direction",
    }
