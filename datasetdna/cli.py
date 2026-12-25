"""Command-line entry point. Subcommands are added phase by phase.

    datasetdna crawl --hub openml --limit 200 --max-mb 500 [--dry-run] [--from-start]
    datasetdna stats
    datasetdna fingerprint my.csv -o my.sketch.json   # on your machine; raw data stays there
    datasetdna lookup my.sketch.json [--api http://127.0.0.1:8000]
    datasetdna serve [--port 8000] [--production]

The crawl keeps everything in one work folder (default ``data/cache/crawl``, gitignored):
``sketches.sqlite``, ``graph.sqlite``, ``ledger.sqlite``, ``crawl.log`` and
``last_crawl.json``. See ``docs/CRAWL.md``.
"""

from __future__ import annotations

import argparse
import importlib
import json
import logging
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from datasetdna import __version__
from datasetdna.config import load_settings
from datasetdna.logging import JsonFormatter, configure_logging

HUBS = ("openml", "uci", "pmlb")
LEDGER_MODULE = "datasetdna.crawl.checkpoint"  # the owner's ledger (loop 16)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="datasetdna", description=__doc__.split("\n")[0])
    parser.add_argument("--version", action="version", version=f"datasetdna {__version__}")
    sub = parser.add_subparsers(dest="command")

    crawl = sub.add_parser("crawl", help="index tables from a hub and update the graph")
    crawl.add_argument("--hub", choices=HUBS, required=True)
    crawl.add_argument("--limit", type=int, required=True, help="tables to download at most")
    crawl.add_argument("--max-mb", type=float, default=500.0, help="download budget (MB)")
    crawl.add_argument("--max-file-mb", type=float, default=200.0, help="largest single file")
    crawl.add_argument("--dry-run", action="store_true", help="list and filter only")
    crawl.add_argument("--from-start", action="store_true", help="ignore the saved cursor")
    crawl.add_argument("--work-dir", type=Path, default=None)
    crawl.add_argument("--result", default=None, help="also write results/<name>.json")

    stats = sub.add_parser("stats", help="what the crawl index holds")
    stats.add_argument("--work-dir", type=Path, default=None)
    stats.add_argument("--result", default=None, help="also write results/<name>.json")

    fp = sub.add_parser("fingerprint", help="sketch a CSV, TSV or Parquet file locally")
    fp.add_argument("file", type=Path)
    fp.add_argument("-o", "--out", type=Path, required=True, help="where to write the sketch")

    lk = sub.add_parser("lookup", help="find where a sketch would sit (sends only the sketch)")
    lk.add_argument("sketch", type=Path, help="a file written by `datasetdna fingerprint`")
    lk.add_argument("--api", default=None, help="a running server; default: this machine's index")
    lk.add_argument("--work-dir", type=Path, default=None)

    sv = sub.add_parser("serve", help="start the API (development server)")
    sv.add_argument("--work-dir", type=Path, default=None)
    sv.add_argument("--host", default="127.0.0.1")
    sv.add_argument("--port", type=int, default=8000)
    sv.add_argument(
        "--production", action="store_true", help="serve with waitress, not Flask's dev server"
    )
    return parser


def work_dir(arg: Path | None) -> Path:
    return arg or load_settings().data_cache_dir / "crawl"


def _log_to_file(path: Path) -> None:
    handler = logging.FileHandler(path, encoding="utf-8")
    handler.setFormatter(JsonFormatter())
    logging.getLogger("datasetdna").addHandler(handler)


def frozen_scorer() -> Any:
    """Scores pairs with the frozen Phase 4 bundle (checked by hash, D-048)."""
    from datasetdna.bundle import bundle_path, check_bundle
    from datasetdna.graph import pipeline
    from datasetdna.models import train as tr

    check_bundle(bundle_path())
    bundle = tr.load(bundle_path())

    def score(sketches: Mapping[str, Any], pairs: Sequence[tuple[str, str]]) -> Any:
        return pipeline.score_edges(bundle, sketches, pairs)

    return score


def run_crawl(args: argparse.Namespace) -> dict[str, Any]:
    from benchmark.openml_source import HttpClient
    from datasetdna.crawl import audit
    from datasetdna.crawl.crawler import CrawlConfig, Crawler
    from datasetdna.crawl.filters import Filters
    from datasetdna.crawl.hubs import make_adapter
    from datasetdna.graph.storage import GraphStore
    from datasetdna.index.store import SketchStore

    settings = load_settings()
    folder = work_dir(args.work_dir)
    caps = settings.size_caps
    adapter = make_adapter(args.hub, HttpClient(), max_rows=caps.max_rows, max_cols=caps.max_cols)
    filters = Filters(caps, max_file_bytes=int(args.max_file_mb * 1_000_000))
    cfg = CrawlConfig(
        hub=args.hub,
        limit=args.limit,
        max_bytes=int(args.max_mb * 1_000_000),
        dry_run=args.dry_run,
        from_start=args.from_start,
    )
    ledger_path = folder / "ledger.sqlite"
    if args.dry_run:
        # Read-only: open the ledger only if it exists (opening creates it).
        ledger = None
        if ledger_path.exists():
            ledger = importlib.import_module(LEDGER_MODULE).Ledger(ledger_path)
        crawler = Crawler(adapter, ledger, None, None, filters, settings, None)
        try:
            return crawler.run(cfg).to_json()
        finally:
            if ledger is not None:
                ledger.close()

    folder.mkdir(parents=True, exist_ok=True)
    _log_to_file(folder / "crawl.log")
    tmp_root = folder / "tmp"
    tmp_root.mkdir(exist_ok=True)
    ledger = importlib.import_module(LEDGER_MODULE).Ledger(ledger_path)
    store = SketchStore(folder / "sketches.sqlite")
    graphs = GraphStore(folder / "graph.sqlite")
    try:
        crawler = Crawler(
            adapter, ledger, store, graphs, filters, settings, frozen_scorer(), tmp_root=tmp_root
        )
        out = crawler.run(cfg).to_json()
        out["privacy"] = audit.privacy_report(folder, crawler.needles, store)
        out["index_tables"] = len(store.ids())
        # This process's numbers cover only what it did; a resumed run's totals live in
        # the ledger (states for the hub, bytes for the run).
        out["ledger_counts"] = ledger.counts(cfg.hub)
        out["privacy"]["tables_in_value_scan"] = out["fetched_ok"]
    finally:
        graphs.close()
        store.close()
        ledger.close()
    (folder / "last_crawl.json").write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")
    return out


def run_stats(args: argparse.Namespace) -> dict[str, Any]:
    from datasetdna.crawl.crawler import graph_shape
    from datasetdna.graph.storage import GraphStore
    from datasetdna.index.store import SketchStore

    folder = work_dir(args.work_dir)
    out: dict[str, Any] = {"work_dir": str(folder)}
    if (folder / "ledger.sqlite").exists():
        led = importlib.import_module(LEDGER_MODULE).Ledger(folder / "ledger.sqlite")
        try:
            out["datasets"] = {hub: led.counts(hub) for hub in HUBS}
        finally:
            led.close()
    if (folder / "sketches.sqlite").exists():
        with SketchStore(folder / "sketches.sqlite") as store:
            out["index_tables"] = len(store.ids())
    if (folder / "graph.sqlite").exists():
        with GraphStore(folder / "graph.sqlite") as graphs:
            g = graphs.latest_graph()
            out["edges"] = len(graphs.edges())
            out["graph"] = graph_shape(g) if g is not None else None
    from datasetdna.api.feedback import FeedbackStore

    out["feedback"] = FeedbackStore(folder.parent / "feedback.sqlite").count()  # D-074
    return out


def run_fingerprint(args: argparse.Namespace) -> dict[str, Any]:
    """Sketch a file on this machine. Only the sketch is written; the file is only read."""
    from datasetdna.api.upload import read_table, sketch_file
    from datasetdna.crawl.crawler import sketch_frame

    settings = load_settings()
    caps = settings.size_caps
    df = read_table(args.file, max_rows=caps.max_rows, max_cols=caps.max_cols)
    sketch = sketch_frame(df, settings)
    args.out.write_text(json.dumps(sketch_file(sketch)) + "\n", encoding="utf-8")
    return {"sketch": str(args.out), "n_rows": sketch.n_rows, "n_cols": df.shape[1]}


def run_lookup(args: argparse.Namespace) -> dict[str, Any]:
    body = json.loads(args.sketch.read_text(encoding="utf-8"))
    if args.api:
        import urllib.request

        from benchmark.openml_source import require_http

        req = urllib.request.Request(
            require_http(args.api.rstrip("/") + "/api/lookup"),
            data=json.dumps(body).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=600) as resp:  # scheme checked
            out: dict[str, Any] = json.loads(resp.read().decode("utf-8"))
        return out
    from datasetdna.api.app import create_app, default_config

    app = create_app(default_config(work_dir(args.work_dir)))
    with app.test_client() as client:
        r = client.post("/api/lookup", json=body)
        out = r.get_json()
    if r.status_code != 200:
        raise SystemExit(f"lookup failed: {out.get('message', r.status_code)}")
    return out


def run_serve(args: argparse.Namespace) -> None:
    from datasetdna.api.app import create_app, default_config

    app = create_app(default_config(work_dir(args.work_dir)))
    if args.production:  # the Docker image (D-077)
        import waitress

        waitress.serve(app, host=args.host, port=args.port, threads=4)
    else:
        app.run(host=args.host, port=args.port, debug=False)


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command is None:
        parser.print_help(sys.stdout)
        return 0
    configure_logging(load_settings().log_level)
    if args.command == "serve":
        run_serve(args)
        return 0
    if args.command == "crawl":
        if args.limit < 1 or args.max_mb <= 0:
            parser.error("--limit must be at least 1 and --max-mb above 0")
        out = run_crawl(args)
    elif args.command == "fingerprint":
        out = run_fingerprint(args)
    elif args.command == "lookup":
        out = run_lookup(args)
    else:
        out = run_stats(args)
    if getattr(args, "result", None):
        from datasetdna.results import stamp, write_result

        saved = {k: v for k, v in out.items() if k != "work_dir"}  # no machine paths
        write_result(args.result, saved, provenance=stamp())
    print(json.dumps(out, indent=1, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
