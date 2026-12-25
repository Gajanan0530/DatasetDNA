"""An index folder built by the crawler from the fake hub, and a Flask test client."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import pandas as pd
import pytest
from flask.testing import FlaskClient

from datasetdna.api.app import ApiConfig, create_app
from datasetdna.config import Settings, SizeCaps
from datasetdna.crawl.crawler import CrawlConfig, Crawler
from datasetdna.crawl.filters import Filters
from datasetdna.graph.storage import GraphStore
from datasetdna.index.store import SketchStore
from tests.fakes.ledger import FakeLedger
from tests.integration.crawl_helpers import FakeHub, FakeScorer, hub_tables

CAPS = SizeCaps(min_rows=100, max_rows=10_000, min_cols=3, max_cols=50)


def build_index(folder: Path) -> dict[str, pd.DataFrame]:
    folder.mkdir(parents=True, exist_ok=True)
    tables = hub_tables()
    with SketchStore(folder / "sketches.sqlite") as st, GraphStore(folder / "graph.sqlite") as g:
        Crawler(FakeHub(tables), FakeLedger(), st, g, Filters(CAPS), Settings(), FakeScorer()).run(
            CrawlConfig(hub="fake", limit=10, max_bytes=10**9)
        )
    return tables


@pytest.fixture(scope="module")
def index_dir(tmp_path_factory: pytest.TempPathFactory) -> Path:
    folder = tmp_path_factory.mktemp("api") / "index"
    build_index(folder)
    return folder


@pytest.fixture
def tmp_root(tmp_path: Path) -> Path:
    return tmp_path / "uploads"


@pytest.fixture
def client(index_dir: Path, tmp_root: Path) -> Iterator[FlaskClient]:
    app = create_app(
        ApiConfig(
            lookups_per_minute=0,
            work_dir=index_dir,
            scorer=FakeScorer(),
            tmp_root=tmp_root,
            max_upload_mb=1,
        )
    )
    app.testing = True
    with app.test_client() as c:
        yield c
