"""Phase 11 defaults (D-077): a lookup rate limit per client, and the deployment salt."""

from __future__ import annotations

from pathlib import Path

import pytest

from datasetdna.api.app import ApiConfig, RateLimiter, create_app
from tests.integration.crawl_helpers import FakeScorer


class Clock:
    def __init__(self) -> None:
        self.t = 0.0

    def __call__(self) -> float:
        return self.t


def test_limiter_allows_ten_a_minute_per_client() -> None:
    clock = Clock()
    lim = RateLimiter(10, clock)
    assert all(lim.allow("a") for _ in range(10))
    assert not lim.allow("a")
    assert lim.allow("b")  # another client has its own budget
    clock.t = 59.9
    assert not lim.allow("a")
    clock.t = 60.0
    assert lim.allow("a")  # the oldest call left the window


def test_zero_turns_the_limit_off() -> None:
    lim = RateLimiter(0, Clock())
    assert all(lim.allow("a") for _ in range(1000))


def test_the_eleventh_lookup_in_a_minute_is_429(index_dir: Path, tmp_path: Path) -> None:
    clock = Clock()
    app = create_app(
        ApiConfig(work_dir=index_dir, scorer=FakeScorer(), tmp_root=tmp_path, clock=clock)
    )
    c = app.test_client()
    codes = [c.post("/api/lookup", json={"bad": 1}).status_code for _ in range(11)]
    assert 429 not in codes[:10] and codes[10] == 429
    body = c.post("/api/lookup", json={}).get_json()
    assert body["code"] == "too_many"
    assert c.get("/api/health").status_code == 200  # other routes are not limited
    clock.t = 61.0
    assert c.post("/api/lookup", json={"bad": 1}).status_code != 429


def test_the_salt_comes_from_the_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    from datasetdna.config import load_settings

    assert load_settings().index_salt == "datasetdna-v1-salt"  # local default only
    monkeypatch.setenv("DATASETDNA_INDEX_SALT", "deployment-secret")
    assert load_settings().index_salt == "deployment-secret"
