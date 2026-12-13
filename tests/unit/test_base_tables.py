from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import pytest

from benchmark.base_tables import (
    BaseTable,
    ChecksumMismatchError,
    Registry,
    assign_families,
    cache_path,
    ensure_cached,
    has_parquet_footer,
    is_publishable,
    load_known_duplicates,
    load_registry,
    normalize_name,
    normalize_url,
    save_registry,
)
from benchmark.build_registry import build, candidate_from_openml, exclusion_reason
from benchmark.fetch_base_tables import OverBudgetError, fetch
from benchmark.openml_source import API, HttpClient
from datasetdna.config import Settings
from tests.fakes.http import FIXTURES, FakeOpener


def table(id_: str, name: str, url: str | None = None, **kw: Any) -> BaseTable:
    base: dict[str, Any] = {
        "id": id_,
        "hub": "openml",
        "hub_id": int(id_.split(":")[1]),
        "name": name,
        "version": 1,
        "licence": "Public",
        "publishable": False,
        "upload_date": "2014-01-01",
        "original_data_url": url,
        "n_rows": 500,
        "n_cols": 10,
        "parquet_url": f"https://data.openml.org/{id_}.pq",
    }
    base.update(kw)
    return BaseTable(**base)


def fake_client(op: FakeOpener) -> HttpClient:
    return HttpClient(min_interval=0.0, opener=op, sleep=lambda s: None, clock=lambda: 0.0)


# ----------------------------------------------------------------------------- names


@pytest.mark.parametrize(
    ("raw", "norm"),
    [
        ("credit-g", "creditg"),
        ("credit_g", "creditg"),
        ("195_auto_price", "autoprice"),
        ("kr-vs-kp", "krvskp"),
        ("Breast_W", "breastw"),
    ],
)
def test_normalize_name(raw: str, norm: str) -> None:
    assert normalize_name(raw) == norm


def test_normalize_url() -> None:
    a = normalize_url("https://archive.ics.uci.edu/ml/datasets/Pima+Indians+Diabetes/")
    b = normalize_url("http://www.archive.ics.uci.edu/ml/datasets/pima+indians+diabetes#top")
    assert a == b
    # the query string can be the only thing that tells two datasets apart
    assert normalize_url("https://sci2s.ugr.es/keel/dataset.php?cod=105") != normalize_url(
        "https://sci2s.ugr.es/keel/dataset.php?cod=72"
    )
    assert normalize_url(None) is None
    assert normalize_url("") is None


@pytest.mark.parametrize(
    ("licence", "ok"),
    [
        ("CC0", True),
        ("CC 0: Public Domain", True),
        ("CC0: Public Domain", True),
        ("public domain", True),
        ("CC BY 4.0", True),
        ("CC BY", True),
        ("Public", False),
        ("public", False),
        ("GPL-1", False),
        ("NA", False),
        ("Non-commercial scholarly and teaching purposes.", False),
        ("", False),
    ],
)
def test_publishable_is_conservative(licence: str, ok: bool) -> None:
    assert is_publishable(licence) is ok


def test_known_duplicates_file_loads() -> None:
    groups = load_known_duplicates()
    assert len(groups) == 18 + 1  # 18 from PMLB issue 167, 1 local (D-019)
    assert {"creditg", "german"} in groups
    assert any({"diabetes", "pima"} <= g for g in groups)


# ----------------------------------------------------------------------------- families


def test_families_by_name_url_and_known_duplicates() -> None:
    tables = [
        table("openml:31", "credit-g"),
        table("openml:44096", "credit-g"),  # same name, newer version
        table("openml:5", "german"),  # known duplicate of credit-g
        table("openml:37", "diabetes", url="https://archive.ics.uci.edu/ml/datasets/pima"),
        table("openml:900", "pima-copy", url="https://archive.ics.uci.edu/ml/datasets/pima/"),
        table("openml:61", "iris"),
    ]
    fam = {t.id: t.family_id for t in assign_families(tables, load_known_duplicates())}
    assert fam["openml:31"] == fam["openml:44096"] == fam["openml:5"]
    assert fam["openml:37"] == fam["openml:900"]
    assert len({fam["openml:31"], fam["openml:37"], fam["openml:61"]}) == 3


def test_family_ids_are_deterministic_and_order_free() -> None:
    tables = [
        table("openml:31", "credit-g"),
        table("openml:5", "german"),
        table("openml:61", "iris"),
    ]
    dups = load_known_duplicates()
    a = {t.id: t.family_id for t in assign_families(tables, dups)}
    b = {t.id: t.family_id for t in assign_families(list(reversed(tables)), dups)}
    assert a == b
    assert a["openml:31"] == "fam:openml:31"  # smallest id as a string ("openml:31" < "openml:5")


# ----------------------------------------------------------------------------- build


def test_candidate_from_fixture() -> None:
    desc = json.loads((FIXTURES / "data_31.json").read_text())["data_set_description"]
    t = candidate_from_openml(desc, {"NumberOfInstances": 1000, "NumberOfFeatures": 21}, ["CC18"])
    assert t is not None
    assert (t.id, t.name, t.n_rows, t.n_cols, t.target) == (
        "openml:31",
        "credit-g",
        1000,
        21,
        "class",
    )
    assert t.publishable is False  # licence "Public" is not clear enough


def test_candidate_rejects_inactive_or_missing() -> None:
    desc = {"id": 1, "name": "x", "status": "deactivated", "parquet_url": "u"}
    assert candidate_from_openml(desc, {"NumberOfInstances": 1, "NumberOfFeatures": 1}, []) is None
    desc2 = {"id": 1, "name": "x", "status": "active", "parquet_url": ""}
    assert candidate_from_openml(desc2, {"NumberOfInstances": 1, "NumberOfFeatures": 1}, []) is None
    desc3 = {"id": 1, "name": "x", "status": "active", "parquet_url": "u"}
    assert candidate_from_openml(desc3, {}, []) is None


def test_exclusion_by_size_caps() -> None:
    s = Settings()
    assert exclusion_reason(table("openml:1", "a", n_rows=50), s) == "outside_size_caps"
    assert exclusion_reason(table("openml:1", "a", n_cols=2), s) == "outside_size_caps"
    assert exclusion_reason(table("openml:1", "a"), s) is None
    assert exclusion_reason(None, s) is not None


def test_build_end_to_end_with_fixtures() -> None:
    op = FakeOpener()
    op.json(f"{API}/study/1", {"study": {"data": {"data_id": ["31", "37"]}}})
    op.fixture(f"{API}/data/list/data_id/31,37", "list_31_37.json")
    op.fixture(f"{API}/data/31", "data_31.json")
    op.fixture(f"{API}/data/37", "data_37.json")
    op.head("https://data.openml.org/datasets/0000/0031/dataset_31.pq", 28901)
    op.head("https://data.openml.org/datasets/0000/0037/dataset_37.pq", None)
    reg, summary = build(fake_client(op), {1: "suite-a"}, Settings())
    assert [t.id for t in reg.tables] == ["openml:31", "openml:37"]
    assert summary["n_kept"] == 2
    assert summary["parquet_bytes_total"] == 28901
    assert summary["parquet_bytes_unknown"] == 1
    assert all(t.suites == ["suite-a"] for t in reg.tables)
    assert reg.tables[0].family_id != reg.tables[1].family_id


# ----------------------------------------------------------------------------- registry IO


def test_registry_round_trip(tmp_path: Path) -> None:
    reg = Registry(
        source="test", tables=[table("openml:31", "credit-g", family_id="fam:openml:31")]
    )
    path = tmp_path / "r.yaml"
    save_registry(reg, path)
    assert path.read_text().startswith("# Base-table registry")
    assert load_registry(path) == reg


# ----------------------------------------------------------------------------- cache


def test_ensure_cached_downloads_once_and_verifies(tmp_path: Path) -> None:
    body = b"PAR1-fake"
    t = table("openml:31", "credit-g")
    op = FakeOpener()
    op.bytes(t.parquet_url, body)
    c = fake_client(op)
    path, sha, size = ensure_cached(t, c, tmp_path)
    assert path == cache_path(t, tmp_path) and path.read_bytes() == body
    assert sha == hashlib.sha256(body).hexdigest() and size == len(body)
    ensure_cached(t, c, tmp_path)
    assert op.calls.count(("GET", t.parquet_url)) == 1  # second call served from cache


def test_ensure_cached_checksum_mismatch_deletes_file(tmp_path: Path) -> None:
    t = table("openml:31", "credit-g", sha256="0" * 64)
    op = FakeOpener()
    op.bytes(t.parquet_url, b"other bytes")
    with pytest.raises(ChecksumMismatchError):
        ensure_cached(t, fake_client(op), tmp_path)
    assert not cache_path(t, tmp_path).exists()


def test_fetch_records_sha_and_respects_limit(tmp_path: Path) -> None:
    tables = [table(f"openml:{i}", f"t{i}", parquet_bytes=10) for i in (1, 2, 3)]
    op = FakeOpener()
    for t in tables:
        op.bytes(t.parquet_url, f"data-{t.id}".encode())
    reg, summary = fetch(Registry(source="t", tables=tables), fake_client(op), tmp_path, limit=2)
    assert summary["n_ok"] == 2 and not summary["failures"]
    assert reg.tables[0].sha256 is not None and reg.tables[2].sha256 is None
    assert summary["bytes_fetched"] == len(b"data-openml:1") + len(b"data-openml:2")


def test_fetch_refuses_over_budget(tmp_path: Path) -> None:
    tables = [table("openml:1", "big", parquet_bytes=2_000_000_000)]
    with pytest.raises(OverBudgetError):
        fetch(Registry(source="t", tables=tables), fake_client(FakeOpener()), tmp_path)


def test_fetch_records_failures_and_continues(tmp_path: Path) -> None:
    tables = [table("openml:1", "missing"), table("openml:2", "ok")]
    op = FakeOpener()
    op.bytes(tables[1].parquet_url, b"x")
    _, summary = fetch(Registry(source="t", tables=tables), fake_client(op), tmp_path)
    assert list(summary["failures"]) == ["openml:1"]
    assert summary["n_ok"] == 1


def _bt(hub_id: int, name: str, url: str | None) -> BaseTable:
    return BaseTable(
        id=f"openml:{hub_id}",
        hub="openml",
        hub_id=hub_id,
        name=name,
        version=1,
        licence="Public",
        publishable=False,
        upload_date="2020-01-01",
        original_data_url=url,
        target="y",
        n_rows=100,
        n_cols=5,
        n_missing=0,
        parquet_url=f"https://data.openml.org/{hub_id}.pq",
    )


def test_generic_collection_urls_do_not_merge_families() -> None:
    tables = [
        _bt(1, "christine", "https://automl.chalearn.org/data"),
        _bt(2, "jasmine", "https://automl.chalearn.org/data"),
        _bt(3, "socmob", "https://www.openml.org/search?type=data&id=541"),
        _bt(4, "fps_benchmark", "https://www.openml.org/search?type=data&id=42737"),
        _bt(5, "mfeat-factors", "http://archive.ics.uci.edu/ml/datasets/Multiple+Features"),
        _bt(6, "mfeat-zernike", "http://archive.ics.uci.edu/ml/datasets/Multiple+Features"),
    ]
    fam = {t.name: t.family_id for t in assign_families(tables, [])}
    assert fam["christine"] != fam["jasmine"]
    assert fam["socmob"] != fam["fps_benchmark"]
    assert fam["mfeat-factors"] == fam["mfeat-zernike"]  # a specific page still links


def test_local_duplicate_groups_are_loaded() -> None:
    groups = load_known_duplicates()
    assert any({"winequality", "whitewine", "redwine"} <= g for g in groups)


def test_parquet_footer_check(tmp_path: Path) -> None:
    good, cut, tiny = tmp_path / "g", tmp_path / "c", tmp_path / "t"
    good.write_bytes(b"PAR1" + b"x" * 20 + b"PAR1")
    cut.write_bytes(b"PAR1" + b"x" * 20)
    tiny.write_bytes(b"PAR1")
    assert has_parquet_footer(good)
    assert not has_parquet_footer(cut)
    assert not has_parquet_footer(tiny)


def test_fetch_flags_incomplete_parquet(tmp_path: Path) -> None:
    tables = [table(f"openml:{i}", f"t{i}", parquet_bytes=10) for i in (1, 2)]
    op = FakeOpener()
    op.bytes(tables[0].parquet_url, b"PAR1" + b"x" * 10 + b"PAR1")
    op.bytes(tables[1].parquet_url, b"PAR1" + b"x" * 10)  # cut short, like albert/helena
    reg = Registry(source="t", tables=tables)
    _, summary = fetch(reg, fake_client(op), tmp_path)
    assert summary["failures"] == {}
    assert summary["incomplete_parquet"] == ["openml:2"]
