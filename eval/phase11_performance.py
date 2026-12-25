"""Performance benchmark (Phase 11). Seeded, no network.

Measures, on this machine (its cores and memory are recorded with the numbers):

* **API response time**, in process through Flask's test client (no network stack):
  p50 and p95 over ``N_CALLS`` seeded calls per endpoint, after warm-up calls. Run on
  the Phase 8 crawl index (if present) and on synthetic indexes of 1,000 and 10,000
  unrelated generated tables (the Phase 3 scale-test generator, smaller tables).
* **Fingerprint speed**: rows per second to canonicalize and sketch one table.

Synthetic indexes are built once and cached in `data/cache/experiments/phase11_perf/`.
Their graph is scored with the frozen bundle when it is present, else with a stand-in
that calls nothing related (the API time is then measured on an empty graph).

    uv run python -m eval.phase11_performance [--sizes 1000 10000] [--calls 50]
"""

from __future__ import annotations

import argparse
import contextlib
import io
import json
import os
import platform
import shutil
import statistics
import sys
import time
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from datasetdna.api.app import ApiConfig, create_app
from datasetdna.api.upload import sketch_file
from datasetdna.config import Settings, load_settings
from datasetdna.crawl.crawler import build_graph, sketch_frame
from datasetdna.graph import pipeline as gp
from datasetdna.graph.storage import GraphStore
from datasetdna.index.store import SketchStore
from datasetdna.logging import configure_logging
from datasetdna.results import write_result
from eval.scale_test import _column

RESULT_NAME = "phase11_performance"
SEED = 20261225
N_CALLS = 50
N_WARMUP = 3
SIZES = (1_000, 10_000)
FINGERPRINT_ROWS = 100_000


# --------------------------------------------------------------------------- machine


def machine() -> dict[str, Any]:
    mem = None
    with contextlib.suppress(ValueError, OSError, AttributeError):
        mem = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")
    return {
        "cpus": os.cpu_count(),
        "memory_bytes": mem,
        "platform": platform.platform(),
        "machine": platform.machine(),
        "python": sys.version.split()[0],
    }


# --------------------------------------------------------------------------- timing


def percentiles(ms: Sequence[float]) -> dict[str, float]:
    s = sorted(ms)
    p95 = s[min(len(s) - 1, round(0.95 * (len(s) - 1)))]
    return {"p50_ms": round(statistics.median(s), 2), "p95_ms": round(p95, 2), "n": len(s)}


def time_calls(call: Callable[[int], int], n: int, warmup: int = N_WARMUP) -> dict[str, Any]:
    """Run ``call(i)`` (returns an HTTP status) ``warmup + n`` times; time the last ``n``."""
    statuses: set[int] = set()
    for i in range(warmup):
        call(-1 - i)
    ms = []
    for i in range(n):
        t0 = time.perf_counter()
        statuses.add(call(i))
        ms.append((time.perf_counter() - t0) * 1000)
    return {**percentiles(ms), "statuses": sorted(statuses)}


# --------------------------------------------------------------------------- tables


def generated_table(seed: int, rows: tuple[int, int] = (100, 400)) -> pd.DataFrame:
    """An unrelated table like the Phase 3 scale test's, with fewer rows to sketch fast."""
    rng = np.random.default_rng(seed)
    n = int(rng.integers(*rows))
    return pd.DataFrame({f"g{j}": _column(rng, n) for j in range(int(rng.integers(3, 10)))})


def wide_table(n_rows: int, seed: int = SEED) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    return pd.DataFrame({f"c{j}": _column(rng, n_rows) for j in range(10)})


def fingerprint_speed(settings: Settings, n_rows: int = FINGERPRINT_ROWS) -> dict[str, Any]:
    df = wide_table(n_rows)
    sketch_frame(df.head(1000), settings)  # warm up
    runs = []
    for _ in range(3):
        t0 = time.perf_counter()
        sketch_frame(df, settings)
        runs.append(time.perf_counter() - t0)
    best = min(runs)
    return {
        "rows": n_rows,
        "cols": df.shape[1],
        "seconds_best_of_3": round(best, 3),
        "rows_per_second": int(n_rows / best),
    }


# --------------------------------------------------------------------------- indexes


def scorer_or_none() -> Any:
    try:
        from datasetdna.cli import frozen_scorer

        return frozen_scorer()
    except Exception:  # no bundle on this machine: measure the API on an empty graph
        return None


def build_synthetic(folder: Path, n: int, settings: Settings, scorer: Any) -> dict[str, Any]:
    done = folder / "built.json"
    if done.exists():
        return dict(json.loads(done.read_text("utf-8")))
    shutil.rmtree(folder, ignore_errors=True)
    folder.mkdir(parents=True)
    t0 = time.perf_counter()
    with SketchStore(folder / "sketches.sqlite") as st, GraphStore(folder / "graph.sqlite") as g:
        for i in range(n):
            df = generated_table(SEED + i)
            meta: dict[str, str | int] = {
                "name": f"synthetic {i}",
                "hub": "synthetic",
                "n_rows": len(df),
                "n_cols": df.shape[1],
                "upload_date": "2026-01-01",
            }
            st.put(f"synthetic:{i}", sketch_frame(df, settings), meta)
        t_sketch = time.perf_counter() - t0
        pairs = gp.candidate_pairs(st)
        t1 = time.perf_counter()
        edges = scorer(dict(st.items()), pairs) if scorer else []
        t_score = time.perf_counter() - t1
        g.put_edges(edges)
        g.save_graph(build_graph(st, edges))
    info = {
        "tables": n,
        "candidate_pairs": len(pairs),
        "edges": len(edges),
        "scored_with": "frozen bundle" if scorer else "none (empty graph)",
        "build_seconds": {"sketch": round(t_sketch, 1), "score": round(t_score, 1)},
    }
    done.write_text(json.dumps(info), encoding="utf-8")
    return info


# --------------------------------------------------------------------------- the API


def api_latency(folder: Path, scorer: Any, settings: Settings, n: int) -> dict[str, Any]:
    app = create_app(
        ApiConfig(work_dir=folder, scorer=scorer, settings=settings, lookups_per_minute=0,
                  tmp_root=folder / "tmp", feedback_path=folder / "perf_feedback.sqlite")
    )  # fmt: skip
    c = app.test_client()
    with SketchStore(folder / "sketches.sqlite") as st:
        ids = sorted(st.ids())
    with GraphStore(folder / "graph.sqlite") as g:
        edges = [(e.a, e.b) for e in g.edges()]
    rng = np.random.default_rng(SEED)
    pick = [ids[int(rng.integers(0, len(ids)))] for _ in range(n + N_WARMUP)]
    words = ["a", "data", "iris", "credit", "synthetic 1", "wine", "z"]
    upload = generated_table(SEED - 1, rows=(1000, 1001))
    csv = upload.to_csv(index=False).encode("utf-8")
    body = {"format_version": 1, "sketch": sketch_file(sketch_frame(upload, settings))["sketch"]}

    def at(i: int) -> str:
        return pick[i % len(pick)]

    calls: dict[str, Callable[[int], int]] = {
        "GET /api/health": lambda i: c.get("/api/health").status_code,
        "GET /api/stats": lambda i: c.get("/api/stats").status_code,
        "GET /api/datasets?q=": lambda i: (
            c.get("/api/datasets", query_string={"q": words[i % len(words)]}).status_code
        ),
        "GET /api/datasets/{id}": lambda i: c.get(f"/api/datasets/{at(i)}").status_code,
        "GET /api/datasets/{id}/relatives": lambda i: (
            c.get(f"/api/datasets/{at(i)}/relatives").status_code
        ),
        "GET /api/graph": lambda i: c.get("/api/graph").status_code,
    }
    if edges:
        calls["GET /api/edges/{a}/{b}"] = lambda i: (
            c.get("/api/edges/{}/{}".format(*edges[i % len(edges)])).status_code
        )
    if scorer is not None:
        calls["POST /api/lookup (sketch)"] = lambda i: c.post("/api/lookup", json=body).status_code
        calls["POST /api/lookup (file)"] = lambda i: (
            c.post(
                "/api/lookup",
                data={"file": (io.BytesIO(csv), "upload.csv")},
                content_type="multipart/form-data",
            ).status_code
        )
    lookups = n if scorer is not None else 0
    out = {
        name: time_calls(fn, max(5, n // 5) if "lookup" in name else n)
        for name, fn in calls.items()
    }
    return {"tables": len(ids), "edges_in_graph": len(edges), "lookup_calls": lookups,
            "endpoints": out}  # fmt: skip


def main(argv: Sequence[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=(__doc__ or "").split("\n")[0])
    ap.add_argument("--sizes", type=int, nargs="*", default=list(SIZES))
    ap.add_argument("--calls", type=int, default=N_CALLS)
    args = ap.parse_args(argv)
    configure_logging("WARNING")
    settings = load_settings()
    scorer = scorer_or_none()
    out: dict[str, Any] = {
        "machine": machine(),
        "seed": SEED,
        "method": "Flask test client in process; p50/p95 over seeded calls after warm-up",
        "model": "frozen bundle" if scorer else "not loaded",
        "fingerprint": fingerprint_speed(settings),
        "indexes": {},
    }
    crawl = settings.data_cache_dir / "crawl"
    if (crawl / "sketches.sqlite").exists():
        out["indexes"]["phase8_crawl"] = api_latency(crawl, scorer, settings, args.calls)
    base = settings.data_cache_dir / "experiments" / "phase11_perf"
    for n in args.sizes:
        folder = base / f"synthetic_{n}"
        build = build_synthetic(folder, n, settings, scorer)
        out["indexes"][f"synthetic_{n}"] = {
            "build": build,
            **api_latency(folder, scorer, settings, args.calls),
        }
    print(write_result(RESULT_NAME, out))
    for name, ix in out["indexes"].items():
        worst = max(ix["endpoints"].items(), key=lambda kv: kv[1]["p95_ms"])
        print(f"{name}: {ix['tables']} tables; slowest p95 {worst[0]} {worst[1]['p95_ms']} ms")
    print(f"fingerprint: {out['fingerprint']['rows_per_second']} rows/s")


if __name__ == "__main__":
    main()
