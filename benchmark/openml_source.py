"""Read-only access to OpenML metadata and Parquet files, for Phase 1 base tables.

- No API key: OpenML's authentication docs say reading needs no account (D-013).
- Parquet only, from data.openml.org. The ARFF links live on a host we do not use.
- Polite: at most one request per ``min_interval`` seconds, and backoff on 429 / 5xx.
- Testable: the network call is one injectable function, so tests never touch the network.
"""

from __future__ import annotations

import hashlib
import json
import os
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

API = "https://www.openml.org/api/v1/json"
# Generic client name: no personal details in requests (privacy rule).
USER_AGENT = "datasetdna-benchmark/0.0.1 (academic research; read-only)"
RETRY_STATUS = {429, 500, 502, 503, 504}


class Response(Protocol):
    status: int

    def read(self, amt: int | None = ...) -> bytes: ...

    def getheader(self, name: str, default: str | None = ...) -> str | None: ...

    def __enter__(self) -> Response: ...

    def __exit__(self, *args: object) -> None: ...


Opener = Callable[[urllib.request.Request, float], Response]


def require_http(url: str) -> str:
    """Only http(s): urllib would also open file:// and other schemes (Phase 11 audit)."""
    if urllib.parse.urlsplit(url).scheme not in ("http", "https"):
        raise HttpError(url, None, "only http and https URLs are fetched")
    return url


def _default_opener(req: urllib.request.Request, timeout: float) -> Response:
    require_http(req.full_url)
    resp: Response = urllib.request.urlopen(req, timeout=timeout)  # scheme checked above
    return resp


class HttpError(RuntimeError):
    def __init__(self, url: str, status: int | None, reason: str) -> None:
        super().__init__(f"{status} {reason} for {url}")
        self.url = url
        self.status = status


@dataclass
class HttpClient:
    """Rate-limited HTTP client with exponential backoff."""

    min_interval: float = 0.5
    retries: int = 4
    backoff: float = 2.0
    timeout: float = 60.0
    opener: Opener = _default_opener
    sleep: Callable[[float], None] = time.sleep
    clock: Callable[[], float] = time.monotonic
    _last: float | None = field(default=None, init=False, repr=False)
    requests_made: int = field(default=0, init=False)

    def _wait_turn(self) -> None:
        if self._last is not None:
            gap = self.clock() - self._last
            if gap < self.min_interval:
                self.sleep(self.min_interval - gap)
        self._last = self.clock()

    def _open(self, url: str, method: str = "GET") -> Response:
        req = urllib.request.Request(url, method=method, headers={"User-Agent": USER_AGENT})
        delay = self.backoff
        for attempt in range(self.retries + 1):
            self._wait_turn()
            self.requests_made += 1
            try:
                return self.opener(req, self.timeout)
            except urllib.error.HTTPError as e:
                if e.code not in RETRY_STATUS or attempt == self.retries:
                    raise HttpError(url, e.code, str(e.reason)) from e
            except (urllib.error.URLError, TimeoutError) as e:
                if attempt == self.retries:
                    raise HttpError(url, None, str(e)) from e
            self.sleep(delay)
            delay *= 2
        raise AssertionError("unreachable")  # pragma: no cover

    def get_json(self, url: str) -> Any:
        with self._open(url) as resp:
            return json.loads(resp.read().decode("utf-8"))

    def get_text(self, url: str) -> str:
        with self._open(url) as resp:
            body: bytes = resp.read()
        return body.decode("utf-8", errors="replace")

    def head_size(self, url: str) -> int | None:
        with self._open(url, method="HEAD") as resp:
            value = resp.getheader("Content-Length")
        return int(value) if value is not None and value.isdigit() else None

    def download(self, url: str, dest: Path, chunk: int = 1 << 20) -> tuple[int, str]:
        """Stream ``url`` to ``dest`` atomically. Returns (bytes written, sha256 hex).

        With ``DATASETDNA_DOWNLOAD_LEDGER`` and ``DATASETDNA_DOWNLOAD_BUDGET`` set, every
        download in every process adds its bytes to one ledger file, and a download that
        would pass the budget stops mid-stream (``make reproduce``, D-076).
        """
        dest.parent.mkdir(parents=True, exist_ok=True)
        tmp = dest.with_suffix(dest.suffix + ".part")
        digest = hashlib.sha256()
        size = 0
        budget = _budget()
        spent = ledger_total(budget[0]) if budget else 0
        if budget and spent >= budget[1]:
            raise DownloadBudgetError(f"download budget of {budget[1]} bytes is used up")
        try:
            with self._open(url) as resp, tmp.open("wb") as fh:
                while block := resp.read(chunk):
                    if budget and spent + size + len(block) > budget[1]:
                        raise DownloadBudgetError(
                            f"{url}: would pass the {budget[1]}-byte download budget"
                        )
                    fh.write(block)
                    digest.update(block)
                    size += len(block)
        except BaseException:
            tmp.unlink(missing_ok=True)
            if budget:
                _record(budget[0], size)
            raise
        if budget:
            _record(budget[0], size)
        tmp.replace(dest)
        return size, digest.hexdigest()


class DownloadBudgetError(RuntimeError):
    """A download would pass the run's shared byte budget."""


_LEDGER_LOCK = threading.Lock()


def _budget() -> tuple[Path, int] | None:
    path, limit = (
        os.environ.get("DATASETDNA_DOWNLOAD_LEDGER"),
        os.environ.get("DATASETDNA_DOWNLOAD_BUDGET"),
    )
    return (Path(path), int(limit)) if path and limit else None


def ledger_total(path: Path) -> int:
    """Bytes downloaded so far by every process sharing this ledger."""
    if not path.exists():
        return 0
    return sum(int(x) for x in path.read_text(encoding="utf-8").split() if x.isdigit())


def _record(path: Path, size: int) -> None:
    with _LEDGER_LOCK, path.open("a", encoding="utf-8") as fh:
        fh.write(f"{size}\n")


# ----------------------------------------------------------------------------- OpenML calls


def study_data_ids(client: HttpClient, study_id: int) -> list[int]:
    body = client.get_json(f"{API}/study/{study_id}")
    study = body.get("study", body)
    return [int(x) for x in study.get("data", {}).get("data_id", [])]


def _batches(ids: list[int], size: int) -> Iterator[list[int]]:
    for i in range(0, len(ids), size):
        yield ids[i : i + size]


def list_qualities(
    client: HttpClient, ids: Iterable[int], batch: int = 100
) -> dict[int, dict[str, float]]:
    """NumberOfInstances / NumberOfFeatures / NumberOfMissingValues per dataset id."""
    wanted = {"NumberOfInstances", "NumberOfFeatures", "NumberOfMissingValues"}
    out: dict[int, dict[str, float]] = {}
    for chunk in _batches(sorted(set(ids)), batch):
        body = client.get_json(f"{API}/data/list/data_id/{','.join(map(str, chunk))}")
        out.update(parse_quality_list(body, wanted))
    return out


def parse_quality_list(body: dict[str, Any], wanted: set[str]) -> dict[int, dict[str, float]]:
    out: dict[int, dict[str, float]] = {}
    for ds in body.get("data", {}).get("dataset", []):
        q = {
            item["name"]: float(item["value"])
            for item in ds.get("quality", [])
            if item.get("name") in wanted and item.get("value") not in (None, "")
        }
        out[int(ds["did"])] = q
    return out


def describe(client: HttpClient, data_id: int) -> dict[str, Any]:
    body = client.get_json(f"{API}/data/{data_id}")
    desc: dict[str, Any] = body["data_set_description"]
    return desc
