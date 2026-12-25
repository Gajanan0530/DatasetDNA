"""The performance script's timing helpers and a tiny end-to-end run. No network."""

from __future__ import annotations

from pathlib import Path

from datasetdna.config import Settings
from eval import phase11_performance as pf


def test_percentiles() -> None:
    out = pf.percentiles([float(x) for x in range(1, 101)])
    assert out["p50_ms"] == 50.5 and out["p95_ms"] == 95.0 and out["n"] == 100


def test_time_calls_records_statuses() -> None:
    seen: list[int] = []

    def call(i: int) -> int:
        seen.append(i)
        return 200

    out = pf.time_calls(call, n=4, warmup=2)
    assert seen == [-1, -2, 0, 1, 2, 3] and out["statuses"] == [200] and out["n"] == 4


def test_generated_tables_are_seeded() -> None:
    assert pf.generated_table(7).equals(pf.generated_table(7))
    assert 100 <= len(pf.generated_table(7)) < 400


def test_small_synthetic_index_end_to_end(tmp_path: Path) -> None:
    settings = Settings()
    info = pf.build_synthetic(tmp_path / "ix", 12, settings, scorer=None)
    assert info["tables"] == 12 and info["edges"] == 0
    assert pf.build_synthetic(tmp_path / "ix", 12, settings, scorer=None) == info  # cached
    out = pf.api_latency(tmp_path / "ix", None, settings, n=5)
    assert out["tables"] == 12
    assert all(e["statuses"] == [200] for e in out["endpoints"].values())
    assert "POST /api/lookup (sketch)" not in out["endpoints"]  # no model, no lookup
