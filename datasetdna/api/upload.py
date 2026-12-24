"""Upload mode: turn a user's table or local sketch into a sketch, keeping nothing.

Two paths (D-072):

1. **Local sketch (recommended):** ``datasetdna fingerprint my.csv`` writes a sketch on the
   user's machine; only that JSON is sent. ``parse_sketch`` validates it strictly.
2. **Server file:** a CSV, TSV or Parquet file. ``sketch_upload`` writes it to a private
   temporary folder, reads it with pandas or pyarrow only, sketches it, and deletes the
   folder in ``finally``. The format is decided by the file's bytes, not its name: Parquet
   starts with ``PAR1``; anything else must be UTF-8 text with a comma, tab, semicolon or
   pipe separator. Pickle, Excel, zip and gzip are refused, so no uploaded byte can run code.

A killed server cannot run ``finally``, so ``remove_stale_tmp`` clears leftover folders at
start (the Phase 8 lesson, NEGATIVE_RESULTS).
"""

from __future__ import annotations

import csv
import json
import shutil
import tempfile
from collections.abc import Mapping
from pathlib import Path
from typing import IO, Any

import pandas as pd

from benchmark.generate import normalize_frame
from datasetdna.config import Settings
from datasetdna.crawl.crawler import sketch_frame
from datasetdna.fingerprint.settings import chosen_settings
from datasetdna.fingerprint.table_sketch import TableSketch
from datasetdna.index.store import FORMAT_VERSION, sketch_from_json, sketch_to_json

TMP_PREFIX = "datasetdna-upload-"
PARQUET_MAGIC = b"PAR1"
REFUSED_MAGIC = {
    b"\x80": "a pickle",
    b"PK\x03\x04": "a zip or Excel file",
    b"\x1f\x8b": "a gzip file",
    b"\xd0\xcf\x11\xe0": "an old Excel file",
}
SEPARATORS = ",\t;|"
SNIFF_BYTES = 64 * 1024
MAX_SKETCH_BYTES = 8 * 1024 * 1024


class UploadError(ValueError):
    """The upload cannot be used; the message is safe to show (no values, no paths)."""


def remove_stale_tmp(root: Path) -> int:
    """Delete upload folders a killed server left behind; returns how many."""
    if not root.is_dir():
        return 0
    stale = [d for d in root.iterdir() if d.is_dir() and d.name.startswith(TMP_PREFIX)]
    for d in stale:
        shutil.rmtree(d, ignore_errors=True)
    return len(stale)


def sniff_kind(head: bytes) -> str:
    """'parquet' or 'text'; raises UploadError for formats that are refused."""
    if head.startswith(PARQUET_MAGIC):
        return "parquet"
    for magic, what in REFUSED_MAGIC.items():
        if head.startswith(magic):
            raise UploadError(f"this looks like {what}; send CSV, TSV or Parquet")
    try:
        head.decode("utf-8")
    except UnicodeDecodeError as exc:
        # A cut in the middle of a multi-byte character at the end is fine.
        if exc.start < len(head) - 3:
            raise UploadError("the file is not UTF-8 text, CSV, TSV or Parquet") from None
    if b"\x00" in head:
        raise UploadError("the file is not UTF-8 text, CSV, TSV or Parquet")
    return "text"


def read_table(path: Path, *, max_rows: int, max_cols: int) -> pd.DataFrame:
    with path.open("rb") as f:
        head = f.read(SNIFF_BYTES)
    if not head:
        raise UploadError("the file is empty")
    kind = sniff_kind(head)
    try:
        if kind == "parquet":
            df = pd.read_parquet(path)
        else:
            text = head.decode("utf-8", errors="ignore")
            try:
                sep = csv.Sniffer().sniff(text, delimiters=SEPARATORS).delimiter
            except csv.Error:
                sep = ","
            df = pd.read_csv(path, sep=sep, nrows=max_rows + 1, encoding="utf-8")
    except UploadError:
        raise
    except Exception as exc:  # parser messages can quote cell values: keep the class only
        raise UploadError(f"the file could not be read as a table ({type(exc).__name__})") from None
    if len(df) == 0 or df.shape[1] == 0:
        raise UploadError("the table has no rows or no columns")
    if len(df) > max_rows or df.shape[1] > max_cols:
        raise UploadError(f"the table is larger than {max_rows} rows or {max_cols} columns")
    return normalize_frame(df)


def sketch_upload(stream: IO[bytes], tmp_root: Path, settings: Settings) -> TableSketch:
    """Sketch an uploaded file; the raw bytes exist only inside this call."""
    tmp_root.mkdir(parents=True, exist_ok=True)
    folder = Path(tempfile.mkdtemp(prefix=TMP_PREFIX, dir=tmp_root))
    try:
        path = folder / "upload.bin"  # never the user's file name
        with path.open("wb") as out:
            shutil.copyfileobj(stream, out)
        caps = settings.size_caps
        df = read_table(path, max_rows=caps.max_rows, max_cols=caps.max_cols)
        path.unlink()
        try:
            return sketch_frame(df, settings)
        except Exception as exc:
            raise UploadError(
                f"the table could not be fingerprinted ({type(exc).__name__})"
            ) from None
    finally:
        shutil.rmtree(folder, ignore_errors=True)


def sketch_file(sketch: TableSketch) -> dict[str, Any]:
    """What ``datasetdna fingerprint`` writes, and what ``POST /api/lookup`` reads."""
    return {"format_version": FORMAT_VERSION, "sketch": json.loads(sketch_to_json(sketch))}


def parse_sketch(
    obj: Any, settings: Settings, *, format_version: int = FORMAT_VERSION
) -> TableSketch:
    """Validate a sketch sent by the local CLI: shape, format version and settings."""
    if format_version != FORMAT_VERSION:
        raise UploadError(
            f"the sketch has format {format_version!r}, this server reads {FORMAT_VERSION}"
        )
    if not isinstance(obj, Mapping):
        raise UploadError("'sketch' must be the JSON object written by `datasetdna fingerprint`")
    try:
        text = json.dumps(obj, allow_nan=False)
    except (TypeError, ValueError):
        raise UploadError("the sketch is not valid JSON numbers and text") from None
    if len(text) > MAX_SKETCH_BYTES:
        raise UploadError("the sketch is too large")
    try:
        sketch = sketch_from_json(text)
    except Exception as exc:
        raise UploadError(f"the sketch is not valid ({type(exc).__name__})") from None
    if sketch.settings != chosen_settings(settings):
        raise UploadError("the sketch was made with other fingerprint settings than this index")
    return sketch
