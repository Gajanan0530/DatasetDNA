"""Privacy checks on whole table fingerprints (spec: store only salted hashes,
sketches and metadata).

Runs the owner's ``sketch_table`` on the golden tables, for every design, and
checks what a saved fingerprint could leak. Skipped until the owner modules
exist (``make test-owner`` runs them strictly).
"""

from __future__ import annotations

import dataclasses
from collections.abc import Iterator
from typing import Any

import pytest

from tests.golden.generate import build_golden
from tests.owner import import_owner_module

pytestmark = pytest.mark.owner_pending
ts = import_owner_module("datasetdna.fingerprint.table_sketch")
cs = import_owner_module("datasetdna.fingerprint.column_sketch")
canon = import_owner_module("datasetdna.canonical.canonicalize")
types = import_owner_module("datasetdna.canonical.types")

SALT_A = "privacy-test-salt-a"
SALT_B = "privacy-test-salt-b"
SENTINELS = {0, 2**64 - 1}  # MISSING_HASH and an empty MinHash slot
DESIGNS = {"D1": ts.D1, "D2": ts.D2, "D3": ts.D3}


@pytest.fixture(scope="module")
def tables() -> dict[str, Any]:
    return {name: canon.canonicalize(df) for name, df in build_golden().tables.items()}


def stored_hashes(sketch: Any) -> Iterator[int]:
    """Every hash a table fingerprint stores."""
    for col in sketch.columns:
        yield from col.exact.values
        for _, vs in col.rounded:
            yield from vs.values
        for h, _ in col.patterns:
            yield h
    if sketch.rows is not None:
        for r in sketch.rows.rows:
            yield from r.exact
            yield from r.coarse


def text_values(table: Any) -> set[str]:
    """Distinct text and categorical cells long enough to spot in a dump."""
    out: set[str] = set()
    for info in table.columns:
        if info.kept and info.kind in (types.ColumnKind.TEXT, types.ColumnKind.CATEGORICAL):
            out |= {v for v in table.data[info.name].dropna().unique() if len(str(v)) >= 3}
    return out


@pytest.mark.parametrize("design", sorted(DESIGNS))
def test_no_text_cell_appears_in_a_fingerprint(tables: dict[str, Any], design: str) -> None:
    assert sum(len(text_values(t)) for t in tables.values()) > 0  # the check is not vacuous
    for name, table in tables.items():
        sketch = ts.sketch_table(table, salt=SALT_A, settings=DESIGNS[design])
        dump = repr(dataclasses.asdict(sketch))
        names = set(table.data.columns)  # column names may be stored
        leaked = sorted(v for v in text_values(table) if v in dump and v not in names)
        assert not leaked, f"{name}: raw cells in the fingerprint: {leaked[:5]}"


@pytest.mark.parametrize("design", sorted(DESIGNS))
def test_another_salt_changes_every_stored_hash(tables: dict[str, Any], design: str) -> None:
    for name, table in tables.items():
        a = ts.sketch_table(table, salt=SALT_A, settings=DESIGNS[design])
        b = ts.sketch_table(table, salt=SALT_B, settings=DESIGNS[design])
        ha = set(stored_hashes(a)) - SENTINELS
        hb = set(stored_hashes(b)) - SENTINELS
        assert ha, f"{name}: no hashes stored"
        assert not ha & hb, f"{name}: {len(ha & hb)} hashes did not depend on the salt"


def test_low_cardinality_columns_are_marked_sensitive(tables: dict[str, Any]) -> None:
    for table in tables.values():
        sketch = ts.sketch_table(table, salt=SALT_A)
        low = {c.name for c in table.columns if c.kept and c.low_cardinality}
        for col in sketch.columns:
            assert col.sensitive == (col.name in low)
