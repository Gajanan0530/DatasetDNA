from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

import pytest

from benchmark.openml_source import (
    API,
    USER_AGENT,
    HttpClient,
    HttpError,
    describe,
    list_qualities,
    study_data_ids,
)
from tests.fakes.http import FakeOpener, FakeResponse


def client(opener: FakeOpener, sleeps: list[float] | None = None) -> HttpClient:
    log = sleeps if sleeps is not None else []
    return HttpClient(min_interval=0.0, opener=opener, sleep=log.append, clock=lambda: 0.0)


def test_study_ids_from_fixture() -> None:
    op = FakeOpener()
    op.fixture(f"{API}/study/99", "study_99_trimmed.json")
    assert study_data_ids(client(op), 99) == [3, 6, 11, 12, 14]


def test_list_qualities_parses_numbers() -> None:
    op = FakeOpener()
    op.fixture(f"{API}/data/list/data_id/31,37", "list_31_37.json")
    q = list_qualities(client(op), [37, 31, 31])
    assert q[31]["NumberOfInstances"] == 1000.0
    assert q[37]["NumberOfFeatures"] == 9.0
    assert "NumberOfClasses" not in q[31]  # only the wanted fields


def test_describe_fixture() -> None:
    op = FakeOpener()
    op.fixture(f"{API}/data/31", "data_31.json")
    d = describe(client(op), 31)
    assert d["name"] == "credit-g"
    assert d["parquet_url"].startswith("https://data.openml.org/")


def test_retries_on_429_then_succeeds() -> None:
    op = FakeOpener()
    url = f"{API}/data/31"
    op.fail("GET", url, [429, 503], then=lambda: FakeResponse(b'{"ok": 1}'))
    sleeps: list[float] = []
    c = HttpClient(min_interval=0.0, backoff=1.0, opener=op, sleep=sleeps.append, clock=lambda: 0.0)
    assert c.get_json(url) == {"ok": 1}
    assert sleeps == [1.0, 2.0]  # exponential backoff
    assert c.requests_made == 3


def test_does_not_retry_on_404() -> None:
    op = FakeOpener()
    c = client(op)
    with pytest.raises(HttpError) as exc:
        c.get_json(f"{API}/data/999999")
    assert exc.value.status == 404
    assert c.requests_made == 1


def test_gives_up_after_retries() -> None:
    op = FakeOpener()
    url = f"{API}/data/31"
    op.fail("GET", url, [503] * 10, then=lambda: FakeResponse(b"{}"))
    c = HttpClient(min_interval=0.0, retries=2, opener=op, sleep=lambda s: None, clock=lambda: 0.0)
    with pytest.raises(HttpError):
        c.get_json(url)
    assert c.requests_made == 3


def test_rate_limit_waits_between_requests() -> None:
    op = FakeOpener()
    op.json("https://x/a", {})
    sleeps: list[float] = []
    now = [100.0]
    c = HttpClient(min_interval=0.5, opener=op, sleep=sleeps.append, clock=lambda: now[0])
    c.get_json("https://x/a")
    now[0] += 0.2
    c.get_json("https://x/a")
    assert sleeps == [pytest.approx(0.3)]


def test_user_agent_is_generic() -> None:
    seen: list[str | None] = []

    def opener(req, timeout):  # type: ignore[no-untyped-def]
        seen.append(req.get_header("User-agent"))
        return FakeResponse(b"{}")

    HttpClient(opener=opener, sleep=lambda s: None).get_json("https://x/a")
    assert seen == [USER_AGENT]
    assert "@" not in USER_AGENT  # no email or personal details


def test_head_size() -> None:
    op = FakeOpener()
    op.head("https://x/f.pq", 28901)
    op.head("https://x/g.pq", None)
    c = client(op)
    assert c.head_size("https://x/f.pq") == 28901
    assert c.head_size("https://x/g.pq") is None


def test_download_is_atomic_and_hashed(tmp_path: Path) -> None:
    body = b"parquet-bytes" * 1000
    op = FakeOpener()
    op.bytes("https://x/f.pq", body)
    dest = tmp_path / "sub" / "f.parquet"
    size, sha = client(op).download("https://x/f.pq", dest, chunk=1024)
    assert size == len(body)
    assert sha == hashlib.sha256(body).hexdigest()
    assert dest.read_bytes() == body
    assert not (tmp_path / "sub" / "f.parquet.part").exists()


def test_a_shared_byte_budget_stops_downloads(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from benchmark import openml_source as src

    ledger = tmp_path / "bytes.log"
    monkeypatch.setenv("DATASETDNA_DOWNLOAD_LEDGER", str(ledger))
    monkeypatch.setenv("DATASETDNA_DOWNLOAD_BUDGET", "5000")
    op = FakeOpener()
    op.bytes("https://x/a", b"a" * 3000)
    op.bytes("https://x/b", b"b" * 3000)
    c = client(op)
    c.download("https://x/a", tmp_path / "a")
    assert src.ledger_total(ledger) == 3000
    with pytest.raises(src.DownloadBudgetError):
        c.download("https://x/b", tmp_path / "b", chunk=1000)  # stops mid-stream
    assert not (tmp_path / "b").exists() and not (tmp_path / "b.part").exists()
    assert src.ledger_total(ledger) <= 5000
    with pytest.raises(src.DownloadBudgetError):  # nothing left: refused before starting
        monkeypatch.setenv("DATASETDNA_DOWNLOAD_BUDGET", "3000")
        c.download("https://x/b", tmp_path / "b")


def test_no_ledger_means_no_budget(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("DATASETDNA_DOWNLOAD_LEDGER", raising=False)
    op = FakeOpener()
    op.bytes("https://x/a", b"a" * 3000)
    assert client(op).download("https://x/a", tmp_path / "a")[0] == 3000


@pytest.mark.parametrize("url", ["file:///etc/passwd", "ftp://x/y", "data:,hi", "/local/path"])
def test_only_http_urls_are_opened(url: str) -> None:
    from benchmark import openml_source as src

    with pytest.raises(src.HttpError, match="only http"):
        src.require_http(url)
    with pytest.raises(src.HttpError, match="only http"):
        src._default_opener(_req(url), 1.0)


def _req(url: str) -> Any:
    class R:
        full_url = url

    return R()


def test_http_and_https_pass() -> None:
    from benchmark import openml_source as src

    assert src.require_http("https://www.openml.org/x") == "https://www.openml.org/x"
    assert src.require_http("http://127.0.0.1:8000") == "http://127.0.0.1:8000"
