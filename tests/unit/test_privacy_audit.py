"""The Phase 8 privacy audit on a crawl folder built from the fake hub. No network."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path

import pytest

from datasetdna.config import Settings, SizeCaps
from datasetdna.crawl import audit
from datasetdna.crawl.crawler import CrawlConfig, Crawler
from datasetdna.crawl.filters import Filters
from datasetdna.graph.storage import GraphStore
from datasetdna.index.store import SketchStore
from eval import privacy_audit as pa
from tests.fakes.ledger import FakeLedger
from tests.integration.crawl_helpers import SENTINEL, FakeHub, FakeScorer, hub_tables

FILTERS = Filters(SizeCaps(min_rows=100, max_rows=10_000, min_cols=3, max_cols=50))


def crawl_folder(folder: Path, reasons: list[str]) -> None:
    folder.mkdir(parents=True)
    with SketchStore(folder / "sketches.sqlite") as store, GraphStore(folder / "graph.sqlite") as g:
        c = Crawler(
            FakeHub(hub_tables()), FakeLedger(), store, g, FILTERS, Settings(), FakeScorer()
        )
        out = c.run(CrawlConfig(hub="fake", limit=10, max_bytes=10**9)).to_json()
        con = sqlite3.connect(
            folder / "ledger.sqlite"
        )  # the contract's table, as the audit reads it
        con.execute("CREATE TABLE datasets (dataset_id TEXT, reason TEXT)")
        con.executemany(
            "INSERT INTO datasets VALUES (?, ?)", [(str(i), r) for i, r in enumerate(reasons)]
        )
        con.commit()
        con.close()
        out["privacy"] = audit.privacy_report(folder, c.needles, store)
    (folder / "last_crawl.json").write_text(json.dumps(out), encoding="utf-8")


def test_a_clean_crawl_passes(tmp_path: Path) -> None:
    crawl_folder(tmp_path / "c", ["", "too_few_rows", "ValueError"])
    out = pa.run(tmp_path / "c")
    assert out["pass"] and out["tables_indexed"] == 3
    assert out["checks"]["cell_values"]["values_checked"] > 0
    assert out["value_scan_complete"]  # one process fetched all three tables


def test_a_resumed_crawl_reports_a_partial_value_scan(tmp_path: Path) -> None:
    crawl_folder(tmp_path / "c", [])
    path = tmp_path / "c" / "last_crawl.json"
    out = json.loads(path.read_text("utf-8"))
    out["privacy"]["tables_in_value_scan"] = 1  # the process that fetched the rest was killed
    path.write_text(json.dumps(out), encoding="utf-8")
    res = pa.run(tmp_path / "c")
    assert res["pass"] and not res["value_scan_complete"]
    assert res["checks"]["cell_values"]["tables_covered"] == 1


def test_a_message_as_reason_fails(tmp_path: Path) -> None:
    crawl_folder(tmp_path / "c", ["could not convert 'x' to float"])
    out = pa.run(tmp_path / "c")
    assert not out["pass"] and not out["checks"]["ledger_reasons"]["pass"]


def test_a_leftover_raw_file_fails(tmp_path: Path) -> None:
    crawl_folder(tmp_path / "c", [])
    (tmp_path / "c" / "tmp").mkdir()
    (tmp_path / "c" / "tmp" / "x.parquet").write_bytes(b"PAR1")
    assert not pa.run(tmp_path / "c")["checks"]["raw_files"]["pass"]


def test_a_leaked_value_is_found(tmp_path: Path) -> None:
    folder = tmp_path / "c"
    crawl_folder(folder, [])
    (folder / "crawl.log").write_text(f"oops {SENTINEL}-3\n", encoding="utf-8")
    with SketchStore(folder / "sketches.sqlite") as store:
        rep = audit.privacy_report(folder, {f"{SENTINEL}-3"}, store)
    assert list(rep["files_with_hits"]) == [str(folder / "crawl.log")]  # type: ignore[call-overload]


@pytest.mark.parametrize("bad", ["", "a b", "x" * 70])
def test_reason_pattern(bad: str) -> None:
    assert pa.REASON.match("too_few_rows") and not pa.REASON.match(bad)


def test_a_category_inside_a_column_name_is_not_a_leak(tmp_path: Path) -> None:
    folder = tmp_path / "c"
    crawl_folder(folder, [])
    with SketchStore(folder / "sketches.sqlite") as store:
        col = store.get("fake:a").columns[0].name
        rep = audit.privacy_report(folder, {col[1:]}, store)  # a value that is part of a name
    assert rep["files_with_hits"] == {} and rep["needles_explained_by_names"] == 1
