"""Property tests for the crawl ledger: it matches a plain model (contract guarantee 3)
and survives reopening (guarantee 2). Skipped until ``datasetdna/crawl/checkpoint.py`` exists.
"""

from __future__ import annotations

import tempfile
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from tests.owner import import_owner_module

pytestmark = pytest.mark.owner_pending
ck = import_owner_module("datasetdna.crawl.checkpoint")

HUBS = ("openml", "uci")
IDS = ("1", "2", "3")
VERSIONS = ("v1", "v2")


def clock() -> datetime:
    return datetime(2026, 12, 24, tzinfo=UTC) + timedelta(seconds=1)


op = st.one_of(
    st.tuples(
        st.just("record"),
        st.sampled_from(HUBS),
        st.sampled_from(IDS),
        st.sampled_from(VERSIONS),
        st.sampled_from(ck.STATUSES),
        st.integers(0, 1000),
        st.one_of(st.none(), st.text("abc", min_size=1, max_size=3)),
    ),
    st.tuples(st.just("finish"), st.sampled_from(HUBS)),
    st.tuples(st.just("reopen")),
)


class Model:
    def __init__(self) -> None:
        self.records: dict[tuple[str, str], tuple[str, str]] = {}  # -> (version, status)
        self.bytes: dict[int, int] = {}
        self.cursors: dict[str, str] = {}


@settings(max_examples=60, deadline=None)
@given(st.lists(op, max_size=25))
def test_ledger_matches_model(ops: list[tuple[Any, ...]]) -> None:
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "l.sqlite"
        led = ck.Ledger(path, clock=clock)
        m = Model()
        try:
            for o in ops:
                if o[0] == "reopen":
                    led.close()
                    led = ck.Ledger(path, clock=clock)
                elif o[0] == "finish":
                    led.finish_run(led.start_run(o[1]))
                else:
                    _, hub, did, ver, status, n, cur = o
                    run = led.start_run(hub)
                    reason = "" if status == "ok" else "why"
                    led.record(run, did, ver, status, reason=reason, n_bytes=n, cursor=cur)
                    m.records[(hub, did)] = (ver, status)
                    m.bytes[run] = m.bytes.get(run, 0) + n
                    if cur is not None:
                        m.cursors[hub] = cur
            for hub in HUBS:
                assert led.cursor(hub) == m.cursors.get(hub)
                want = dict.fromkeys(ck.STATUSES, 0)
                for (h, _did), (_ver, status) in m.records.items():
                    if h == hub:
                        want[status] += 1
                assert led.counts(hub) == want
                for did in IDS:
                    rec = led.get(hub, did)
                    expect = m.records.get((hub, did))
                    got = None if rec is None else (rec.version, rec.status)
                    assert got == expect
                    for ver in VERSIONS:
                        fetch = expect is None or expect[0] != ver or expect[1] == "failed"
                        assert led.should_fetch(hub, did, ver) == fetch
            for run, n in m.bytes.items():
                assert led.bytes_downloaded(run) == n
        finally:
            led.close()
