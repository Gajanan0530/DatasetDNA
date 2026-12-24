"""Hub adapters and filters on recorded responses (tests/fixtures/crawl). No network."""

from __future__ import annotations

import datetime as dt
import json
from pathlib import Path
from typing import Any

import pandas as pd
import pytest

from benchmark.openml_source import API as OPENML_API
from benchmark.openml_source import HttpClient
from datasetdna.collectors import uci
from datasetdna.config import SizeCaps
from datasetdna.crawl import filters as fl
from datasetdna.crawl import hubs
from datasetdna.crawl.adapters import DatasetMeta, SkipError, offset_cursor
from tests.fakes.http import FakeOpener, FakeResponse

FIX = Path(__file__).resolve().parents[1] / "fixtures" / "crawl"


def load(name: str) -> Any:
    return json.loads((FIX / name).read_text(encoding="utf-8"))


def text(name: str) -> str:
    return (FIX / name).read_text(encoding="utf-8")


def client(opener: FakeOpener) -> HttpClient:
    return HttpClient(opener=opener, sleep=lambda _s: None)


def cc_page(path: str = "licenses/by/4.0") -> bytes:
    return f'<a href="https://creativecommons.org/{path}/">licence</a>'.encode()


# --------------------------------------------------------------------------- OpenML


def test_openml_list_page_and_cursor() -> None:
    op = FakeOpener()
    op.json(f"{OPENML_API}/data/list/limit/3/offset/0/status/active", load("openml_list_0_3.json"))
    page = hubs.OpenmlAdapter(client(op)).list_page(None, 3)
    assert [m.dataset_id for m in page.items] == ["3", "4", "5"]
    first = page.items[0]
    assert (first.hub, first.name, first.version) == ("openml", "kr-vs-kp", "1")
    assert (first.n_rows, first.n_cols) == (3196, 37)
    assert first.table_id == "openml:3"
    assert page.next_cursor == "3"  # a full page: there may be more


def test_openml_end_of_list_is_412() -> None:
    op = FakeOpener()
    url = f"{OPENML_API}/data/list/limit/3/offset/9/status/active"
    op.fail("GET", url, [412], lambda: FakeResponse(b"{}"))
    page = hubs.OpenmlAdapter(client(op)).list_page("9", 3)
    assert page.items == () and page.next_cursor is None


def test_openml_resolve_fills_licence_url_size_and_date() -> None:
    op = FakeOpener()
    desc = load("openml_data_3.json")
    op.json(f"{OPENML_API}/data/3", desc)
    url = desc["data_set_description"]["parquet_url"]
    op.head(url, 12345)
    meta = DatasetMeta(hub="openml", dataset_id="3", name="kr-vs-kp", version="1")
    got = hubs.OpenmlAdapter(client(op)).resolve(meta)
    assert (got.licence, got.url, got.n_bytes) == ("Public", url, 12345)
    assert not got.publishable
    assert got.upload_date == dt.date(2014, 4, 6)
    assert not got.date_year_only


def test_openml_indexes_any_licence_but_flags_publishable() -> None:
    """D-018 and D-069: OpenML's "Public" is visibility, not a licence. Indexed locally,
    flagged not publishable."""
    op = FakeOpener()
    for did, lic in (("7", "Public"), ("8", "CC0"), ("9", "")):
        op.json(
            f"{OPENML_API}/data/{did}",
            {"data_set_description": {"licence": lic, "parquet_url": f"https://x.test/{did}.pq"}},
        )
        op.head(f"https://x.test/{did}.pq", None)
    ad = hubs.OpenmlAdapter(client(op))
    got = [
        ad.resolve(DatasetMeta(hub="openml", dataset_id=d, name="x", version="1")) for d in "789"
    ]
    assert [(m.licence, m.publishable) for m in got] == [
        ("Public", False),
        ("CC0", True),
        ("unspecified", False),
    ]


def test_openml_resolve_skips_without_parquet() -> None:
    op = FakeOpener()
    op.json(f"{OPENML_API}/data/7", {"data_set_description": {"licence": "CC0", "parquet_url": ""}})
    with pytest.raises(SkipError, match="no_file"):
        hubs.OpenmlAdapter(client(op)).resolve(
            DatasetMeta(hub="openml", dataset_id="7", name="x", version="1")
        )


def test_openml_read_parquet(tmp_path: Path) -> None:
    path = tmp_path / "t.parquet"
    pd.DataFrame({"a": [1, 2], "b": pd.Categorical(["x", "y"])}).to_parquet(path)
    meta = DatasetMeta(hub="openml", dataset_id="1", name="t", version="1")
    df = hubs.OpenmlAdapter(client(FakeOpener())).read(meta, path)
    assert str(df["b"].dtype) == "string"


# --------------------------------------------------------------------------- UCI


def test_uci_list_and_resolve() -> None:
    op = FakeOpener()
    op.json(hubs.UciAdapter.list_url, load("uci_list_3.json"))
    op.json(f"{uci.API}/dataset?id=53", load("uci_dataset_53.json"))
    op.bytes(uci.page_url(53), cc_page())
    ad = hubs.UciAdapter(client(op), max_rows=1000, max_cols=50)
    page = ad.list_page(None, 2)
    assert [m.dataset_id for m in page.items] == ["1", "2"] and page.next_cursor == "2"
    assert ad.list_page("2", 2).next_cursor is None
    got = ad.resolve(DatasetMeta(hub="uci", dataset_id="53", name="Iris", version=""))
    assert got.licence == "CC BY 4.0"
    assert got.upload_date == dt.date(1936, 1, 1) and got.date_year_only  # D-068
    assert got.version == "Tue Sep 12 2023"
    assert got.url.endswith("/53/data.csv") and (got.n_rows, got.n_cols) == (150, 4)


def test_uci_resolve_skips_closed_licence() -> None:
    op = FakeOpener()
    op.json(f"{uci.API}/dataset?id=53", load("uci_dataset_53.json"))
    op.bytes(uci.page_url(53), b"<p>no licence link</p>")
    ad = hubs.UciAdapter(client(op), max_rows=1000, max_cols=50)
    with pytest.raises(SkipError, match="licence"):
        ad.resolve(DatasetMeta(hub="uci", dataset_id="53", name="Iris", version=""))


# --------------------------------------------------------------------------- PMLB


def test_pmlb_parsers() -> None:
    rows = hubs.parse_pmlb_summary(text("pmlb_summary_tsv.txt"))
    assert [r["dataset"] for r in rows] == ["1027_ESL", "adult", "iris"]
    assert hubs.openml_ids_in_metadata(text("pmlb_adult_metadata.yaml")) == [1590]
    assert hubs.openml_ids_in_metadata(text("pmlb_1027_ESL_metadata.yaml")) == []
    sha, size = hubs.parse_lfs_pointer(text("pmlb_adult_pointer.txt"))
    assert size == 497131 and sha.startswith("fb8bc76e")
    with pytest.raises(SkipError):
        hubs.parse_lfs_pointer("not a pointer")


def pmlb_opener() -> FakeOpener:
    op = FakeOpener()
    op.bytes(
        f"{hubs.PMLB_RAW}/pmlb/all_summary_stats.tsv", (FIX / "pmlb_summary_tsv.txt").read_bytes()
    )
    for name in ("adult", "1027_ESL"):
        op.bytes(
            f"{hubs.PMLB_RAW}/datasets/{name}/metadata.yaml",
            (FIX / f"pmlb_{name}_metadata.yaml").read_bytes(),
        )
    op.bytes(
        f"{hubs.PMLB_RAW}/datasets/adult/adult.tsv.gz",
        (FIX / "pmlb_adult_pointer.txt").read_bytes(),
    )
    return op


def test_pmlb_list_and_resolve_with_open_source() -> None:
    op = pmlb_opener()
    op.json(f"{OPENML_API}/data/1590", {"data_set_description": {"licence": "CC0"}})
    ad = hubs.PmlbAdapter(client(op))
    page = ad.list_page(None, 10)
    adult = next(m for m in page.items if m.dataset_id == "adult")
    assert (adult.n_rows, adult.n_cols) == (48842, 15) and page.next_cursor is None
    got = ad.resolve(adult)
    assert got.licence == "CC0" and got.publishable and got.n_bytes == 497131
    assert got.version == "fb8bc76eafa39558"
    assert got.url == f"{hubs.PMLB_MEDIA}/datasets/adult/adult.tsv.gz"


def test_pmlb_skips_without_open_source() -> None:
    op = pmlb_opener()
    op.json(f"{OPENML_API}/data/1590", {"data_set_description": {"licence": "Public"}})
    ad = hubs.PmlbAdapter(client(op))
    for name in ("adult", "1027_ESL"):  # unpublishable OpenML source; no OpenML link
        with pytest.raises(SkipError) as e:
            ad.resolve(DatasetMeta(hub="pmlb", dataset_id=name, name=name, version=""))
        assert e.value.code == "no_open_source"


def test_make_adapter() -> None:
    c = client(FakeOpener())
    assert hubs.make_adapter("pmlb", c, max_rows=1, max_cols=1).hub == "pmlb"
    with pytest.raises(ValueError):
        hubs.make_adapter("kaggle", c, max_rows=1, max_cols=1)  # needs written approval


def test_offset_cursor() -> None:
    assert offset_cursor(None) == 0 and offset_cursor("40") == 40
    with pytest.raises(ValueError):
        offset_cursor("abc")


# --------------------------------------------------------------------------- filters

CAPS = SizeCaps(min_rows=100, max_rows=1000, min_cols=3, max_cols=10)


@pytest.mark.parametrize(
    ("rows", "cols", "reason"),
    [
        (50, 5, fl.TOO_FEW_ROWS),
        (5000, 5, fl.TOO_MANY_ROWS),
        (500, 2, fl.TOO_FEW_COLS),
        (500, 11, fl.TOO_MANY_COLS),
        (500, 5, None),
        (None, None, None),  # unknown sizes pass the listing check
    ],
)
def test_shape_filter(rows: int | None, cols: int | None, reason: str | None) -> None:
    meta = DatasetMeta(hub="h", dataset_id="1", name="t", version="1", n_rows=rows, n_cols=cols)
    assert fl.Filters(CAPS).listed(meta) == reason


def test_resolved_filter() -> None:
    f = fl.Filters(CAPS, max_file_bytes=1000)
    ok = DatasetMeta(hub="h", dataset_id="1", name="t", version="1", licence="Public", url="u")
    assert f.resolved(ok) is None
    assert f.resolved(ok.with_(licence="")) == "licence"
    assert f.resolved(ok.with_(url="")) == "no_file"
    assert f.resolved(ok.with_(n_bytes=1001)) == fl.FILE_TOO_BIG
    assert f.resolved(ok.with_(n_bytes=1000)) is None
