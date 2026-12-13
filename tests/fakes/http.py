"""A fake HTTP opener for tests: serves recorded fixtures, never touches the network."""

from __future__ import annotations

import io
import json
import urllib.error
import urllib.request
from collections.abc import Callable
from email.message import Message
from pathlib import Path
from typing import Any

FIXTURES = Path(__file__).resolve().parents[1] / "fixtures" / "openml"


class FakeResponse:
    def __init__(self, body: bytes, headers: dict[str, str] | None = None, status: int = 200):
        self._buf = io.BytesIO(body)
        self._headers = headers or {}
        self.status = status

    def read(self, amt: int | None = None) -> bytes:
        return self._buf.read() if amt is None else self._buf.read(amt)

    def getheader(self, name: str, default: str | None = None) -> str | None:
        return self._headers.get(name, default)

    def __enter__(self) -> FakeResponse:
        return self

    def __exit__(self, *args: object) -> None:
        return None


def http_error(url: str, code: int) -> urllib.error.HTTPError:
    return urllib.error.HTTPError(url, code, f"status {code}", Message(), None)


class FakeOpener:
    """Maps (method, url) to a response factory. Records every call."""

    def __init__(self) -> None:
        self.routes: dict[tuple[str, str], Callable[[], FakeResponse]] = {}
        self.calls: list[tuple[str, str]] = []

    def json(self, url: str, payload: Any) -> None:
        body = json.dumps(payload).encode()
        self.routes[("GET", url)] = lambda: FakeResponse(body)

    def fixture(self, url: str, name: str) -> None:
        self.json(url, json.loads((FIXTURES / name).read_text(encoding="utf-8")))

    def head(self, url: str, size: int | None) -> None:
        headers = {} if size is None else {"Content-Length": str(size)}
        self.routes[("HEAD", url)] = lambda: FakeResponse(b"", headers)

    def bytes(self, url: str, body: bytes) -> None:
        self.routes[("GET", url)] = lambda: FakeResponse(body)

    def fail(
        self, method: str, url: str, codes: list[int], then: Callable[[], FakeResponse]
    ) -> None:
        remaining = list(codes)

        def respond() -> FakeResponse:
            if remaining:
                raise http_error(url, remaining.pop(0))
            return then()

        self.routes[(method, url)] = respond

    def __call__(self, req: urllib.request.Request, timeout: float) -> FakeResponse:
        key = (req.get_method(), req.full_url)
        self.calls.append(key)
        if key not in self.routes:
            raise http_error(req.full_url, 404)
        return self.routes[key]()
