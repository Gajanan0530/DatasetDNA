"""Upload mode: both paths, refused formats, size limit, and nothing kept. No network."""

from __future__ import annotations

import hashlib
import io
import pickle
from pathlib import Path
from typing import Any

import pandas as pd
import pytest
from flask.testing import FlaskClient

from datasetdna.api import schemas as s
from datasetdna.api import upload
from datasetdna.api.app import ApiConfig, create_app
from datasetdna.config import Settings
from datasetdna.crawl.crawler import sketch_frame
from tests.integration.crawl_helpers import FakeScorer, hub_tables


def files_in(folder: Path) -> list[Path]:
    return [p for p in folder.rglob("*") if p.is_file()] if folder.exists() else []


def digest(folder: Path) -> str:
    h = hashlib.sha256()
    for p in sorted(files_in(folder)):
        h.update(p.name.encode() + p.read_bytes())
    return h.hexdigest()


def post_file(client: FlaskClient, body: bytes, name: str = "mine.csv") -> Any:
    return client.post(
        "/api/lookup", data={"file": (io.BytesIO(body), name)}, content_type="multipart/form-data"
    )


def table_b() -> pd.DataFrame:
    return hub_tables()["b"]


def test_csv_upload_finds_relatives_and_leaves_nothing(
    client: FlaskClient, tmp_root: Path, index_dir: Path
) -> None:
    before = digest(index_dir)
    r = post_file(client, table_b().to_csv(index=False).encode())
    assert r.status_code == 200, r.get_json()
    out = s.LookupOut.model_validate(r.get_json())
    assert out.source == "file" and out.n_rows == 200 and out.candidates_checked > 0
    # The fake scorer makes a chain a -> b -> c -> upload, so the builder keeps c as the
    # direct parent and drops the shortcuts; every linked verdict is still listed.
    assert [x.id for x in out.relatives.parents] == ["fake:c"]
    assert {e.a for e in out.edges} == {"fake:a", "fake:b", "fake:c"}
    assert all(e.b == "upload:your-table" and e.columns is not None for e in out.edges)
    assert files_in(tmp_root) == []  # the raw file is gone
    assert digest(index_dir) == before  # nothing was added to the index


@pytest.mark.parametrize("sep", ["\t", ";"])
def test_tsv_and_semicolon_csv(client: FlaskClient, sep: str) -> None:
    r = post_file(client, table_b().to_csv(index=False, sep=sep).encode(), "x.txt")
    assert r.status_code == 200, r.get_json()
    assert s.LookupOut.model_validate(r.get_json()).n_cols == table_b().shape[1]


def test_parquet_upload(client: FlaskClient) -> None:
    r = post_file(client, table_b().to_parquet(index=False), "x.csv")  # the name is ignored
    assert r.status_code == 200, r.get_json()


def test_local_sketch_path(client: FlaskClient, tmp_root: Path) -> None:
    body = upload.sketch_file(sketch_frame(table_b(), Settings()))
    r = client.post("/api/lookup", json=body)
    assert r.status_code == 200, r.get_json()
    out = s.LookupOut.model_validate(r.get_json())
    via_file = s.LookupOut.model_validate(
        post_file(client, table_b().to_parquet(index=False)).get_json()
    )
    assert out.source == "sketch" and out.relatives == via_file.relatives
    assert files_in(tmp_root) == []


REFUSED = {
    "pickle": pickle.dumps(table_b()),
    "zip": b"PK\x03\x04" + b"\x00" * 64,
    "gzip": b"\x1f\x8b\x08" + b"\x00" * 64,
    "binary": bytes(range(256)) * 4,
    "empty": b"",
    "header only": b"a,b,c\n",
}


@pytest.mark.parametrize("name", REFUSED)
def test_refused_files_leave_nothing(client: FlaskClient, tmp_root: Path, name: str) -> None:
    r = post_file(client, REFUSED[name], "data.csv")
    assert r.status_code == 400 and r.get_json()["code"] == "bad_upload"
    assert "data.csv" not in r.get_json()["message"]  # the file name is never echoed
    assert files_in(tmp_root) == []


def test_parse_error_message_quotes_no_cell(client: FlaskClient, tmp_root: Path) -> None:
    body = b"PAR1this is not really parquet SENTINEL-in-a-cell"
    r = post_file(client, body)
    assert r.status_code == 400 and "SENTINEL" not in r.get_data(as_text=True)
    assert files_in(tmp_root) == []


def test_oversize_upload_is_413(client: FlaskClient, tmp_root: Path) -> None:
    r = post_file(client, b"a,b\n" + b"1,2\n" * 400_000)  # about 1.6 MB > the 1 MB test cap
    assert r.status_code == 413 and r.get_json()["code"] == "too_large"
    assert files_in(tmp_root) == []


@pytest.mark.parametrize(
    "body",
    [
        {"sketch": "not an object"},
        {"sketch": {"n_rows": 1}},
        {"format_version": 99, "sketch": {}},
        {"sketch": {}, "extra": 1},
        ["not", "an", "object"],
    ],
)
def test_bad_sketch_bodies(client: FlaskClient, body: Any) -> None:
    r = client.post("/api/lookup", json=body)
    assert r.status_code == 400 and r.get_json()["code"] == "bad_upload"


def test_sketch_with_other_settings_is_refused(client: FlaskClient) -> None:
    from datasetdna.config import FingerprintChoice

    other = Settings(fingerprint=FingerprintChoice(design="D1"))
    body = upload.sketch_file(sketch_frame(table_b(), other))
    r = client.post("/api/lookup", json=body)
    assert r.status_code == 400 and "settings" in r.get_json()["message"]


def test_no_body_is_400(client: FlaskClient) -> None:
    r = client.post("/api/lookup", data=b"hello", content_type="text/plain")
    assert r.status_code == 400


def test_stale_upload_folders_are_removed_at_start(index_dir: Path, tmp_path: Path) -> None:
    root = tmp_path / "uploads"
    left = root / f"{upload.TMP_PREFIX}dead" / "upload.bin"
    left.parent.mkdir(parents=True)
    left.write_bytes(b"a,b\n1,2\n")
    (root / "not-ours").mkdir()
    create_app(
        ApiConfig(lookups_per_minute=0, work_dir=index_dir, scorer=FakeScorer(), tmp_root=root)
    )
    assert not left.parent.exists() and (root / "not-ours").exists()


def test_sniff_kind() -> None:
    assert upload.sniff_kind(b"PAR1...") == "parquet"
    assert upload.sniff_kind("naïve,b\n".encode()) == "text"
    with pytest.raises(upload.UploadError):
        upload.sniff_kind(b"\x80\x04\x95")
