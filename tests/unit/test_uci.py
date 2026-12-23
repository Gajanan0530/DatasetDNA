"""Tests for datasetdna/collectors/uci.py. Recorded fixtures only, no network."""

from __future__ import annotations

from pathlib import Path

import pytest

from benchmark.openml_source import HttpClient
from datasetdna.collectors import uci
from tests.fakes.http import FakeOpener

FIXTURES = Path(__file__).resolve().parents[1] / "fixtures" / "uci"


def _client(op: FakeOpener) -> HttpClient:
    return HttpClient(min_interval=0.0, opener=op, sleep=lambda _s: None, clock=lambda: 0.0)


def test_describe_from_recorded_fixture() -> None:
    op = FakeOpener()
    op.bytes(f"{uci.API}/dataset?id=144", (FIXTURES / "dataset_144_trimmed.json").read_bytes())
    meta = uci.describe(_client(op), 144)
    assert meta.uci_id == 144
    assert meta.data_url == "https://archive.ics.uci.edu/static/public/144/data.csv"
    assert (meta.n_rows, meta.n_cols, meta.target) == (1000, 20, "class")
    assert meta.page_url == "https://archive.ics.uci.edu/dataset/144"


def test_describe_skips_a_bad_status() -> None:
    op = FakeOpener()
    op.json(f"{uci.API}/dataset?id=9", {"status": 404, "statusText": "Not found"})
    with pytest.raises(uci.UciSkipError):
        uci.describe(_client(op), 9)


@pytest.mark.parametrize(
    ("target", "want"),
    [(["class"], "class"), ("['class']", "class"), (["a", "b"], None), (None, None)],
)
def test_target_parsing(target: object, want: str | None) -> None:
    meta = uci.parse_meta({"uci_id": 1, "name": "x", "target_col": target})
    assert meta.target == want


@pytest.mark.parametrize(
    ("html", "want"),
    [
        ('<a href="https://creativecommons.org/licenses/by/4.0/legalcode">', "CC BY 4.0"),
        ('<a href="https://creativecommons.org/publicdomain/zero/1.0/">', "CC0 1.0"),
        ('<a href="https://creativecommons.org/licenses/by-nc/4.0/legalcode">', "CC BY-NC 4.0"),
        ("<p>no licence here</p>", None),
    ],
)
def test_licence_from_page(html: str, want: str | None) -> None:
    assert uci.licence_from_page(html) == want


def test_licence_reads_the_page() -> None:
    op = FakeOpener()
    op.bytes(uci.page_url(7), b'<html><a href="https://creativecommons.org/licenses/by/4.0/">x</a>')
    assert uci.licence(_client(op), 7) == "CC BY 4.0"
    assert "CC BY-NC 4.0" not in uci.OPEN_LICENCES


def _csv(tmp_path: Path, text: str) -> Path:
    path = tmp_path / "data.csv"
    path.write_text(text, encoding="utf-8")
    return path


def test_read_csv_keeps_the_header(tmp_path: Path) -> None:
    rows = "\n".join(f"{i},{i % 3},k{i % 2}" for i in range(5))
    df = uci.read_csv(_csv(tmp_path, "a,b,c\n" + rows), min_rows=5, max_rows=10, max_cols=3)
    assert list(df.columns) == ["a", "b", "c"]
    assert df.shape == (5, 3)


@pytest.mark.parametrize(
    ("text", "caps"),
    [
        ("a,b\n1,2\n", (5, 10, 5)),  # too few rows
        ("a,b,c\n1,2,3\n", (1, 10, 2)),  # too many columns
        ("a,,c\n1,2,3\n", (1, 10, 5)),  # a column with no header
    ],
)
def test_read_csv_skips_outside_caps(tmp_path: Path, text: str, caps: tuple[int, int, int]) -> None:
    lo, hi, cols = caps
    with pytest.raises(uci.UciSkipError):
        uci.read_csv(_csv(tmp_path, text), min_rows=lo, max_rows=hi, max_cols=cols)


def test_get_text_decodes() -> None:
    op = FakeOpener()
    op.bytes("https://x.test/p", "caf\u00e9".encode())
    assert _client(op).get_text("https://x.test/p") == "caf\u00e9"
