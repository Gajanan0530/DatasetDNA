"""The DatasetDNA Flask app: thin routes over ``service.py``.

    uv run datasetdna serve [--work-dir data/cache/crawl] [--port 8000]

``create_app`` takes the index folder and a scorer. The scorer is the frozen Phase 4 model
in real use (``datasetdna serve``) and a fake in tests; without one, lookups answer 503
and everything else works. The index is read into memory and reread when its files change.
"""

from __future__ import annotations

import os
import threading
import time
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from flask import Flask, Response, jsonify, request
from pydantic import BaseModel, ValidationError
from werkzeug.exceptions import HTTPException

from datasetdna.api import openapi, service
from datasetdna.api import schemas as s
from datasetdna.api.feedback import FeedbackStore, TooSoonError
from datasetdna.api.upload import UploadError, parse_sketch, remove_stale_tmp, sketch_upload
from datasetdna.config import Settings, load_settings
from datasetdna.graph.schema import SCHEMA_VERSION
from datasetdna.logging import get_logger

log = get_logger(__name__)

DEFAULT_MAX_UPLOAD_MB = 50


@dataclass
class ApiConfig:
    work_dir: Path
    scorer: service.Scorer | None = None
    settings: Settings | None = None
    tmp_root: Path | None = None
    max_upload_mb: float = DEFAULT_MAX_UPLOAD_MB
    feedback_path: Path | None = None  # default: feedback.sqlite beside the index folder
    web_dist: Path | None = None  # the built UI (web/dist); served at / when present
    lookups_per_minute: int = 10  # per client address; 0 turns the limit off (D-077)
    clock: Callable[[], float] = time.monotonic


class RateLimiter:
    """At most ``limit`` calls per client in any 60-second window. In memory, per process."""

    WINDOW = 60.0

    def __init__(self, limit: int, clock: Callable[[], float]) -> None:
        self.limit, self.clock = limit, clock
        self._calls: dict[str, deque[float]] = {}
        self._lock = threading.Lock()

    def allow(self, client: str) -> bool:
        if self.limit <= 0:
            return True
        now = self.clock()
        with self._lock:
            q = self._calls.setdefault(client, deque())
            while q and now - q[0] >= self.WINDOW:
                q.popleft()
            if len(q) >= self.limit:
                return False
            q.append(now)
            if len(self._calls) > 10_000:  # forget idle clients so memory stays bounded
                for k in [k for k, v in self._calls.items() if not v or now - v[-1] >= self.WINDOW]:
                    del self._calls[k]
            return True


class ApiError(Exception):
    def __init__(self, status: int, code: str, message: str) -> None:
        super().__init__(message)
        self.status, self.code, self.message = status, code, message


class _Index:
    """The in-memory context, reloaded when the index files change."""

    FILES = ("sketches.sqlite", "graph.sqlite")

    def __init__(self, folder: Path) -> None:
        self.folder = folder
        self._lock = threading.Lock()
        self._stamp: tuple[float, ...] | None = None
        self._ctx: service.Context | None = None

    def _mtimes(self) -> tuple[float, ...]:
        return tuple(
            (self.folder / f).stat().st_mtime if (self.folder / f).exists() else -1.0
            for f in self.FILES
        )

    def get(self) -> service.Context:
        with self._lock:
            stamp = self._mtimes()
            if self._ctx is None or stamp != self._stamp:
                self._ctx = service.load_context(self.folder)
                self._stamp = stamp
            return self._ctx


def _ok(model: BaseModel) -> Response:
    return Response(model.model_dump_json(), mimetype="application/json")


def _error(status: int, code: str, message: str) -> tuple[Response, int]:
    return jsonify(s.ErrorOut(code=code, message=message).model_dump()), status


def create_app(cfg: ApiConfig) -> Flask:
    settings = cfg.settings or load_settings()
    tmp_root = cfg.tmp_root or cfg.work_dir / "tmp"
    app = Flask(__name__)
    app.config["MAX_CONTENT_LENGTH"] = int(cfg.max_upload_mb * 1_000_000)
    app.json.sort_keys = False  # type: ignore[attr-defined]
    index = _Index(cfg.work_dir)
    limiter = RateLimiter(cfg.lookups_per_minute, cfg.clock)
    feedback_store = FeedbackStore(cfg.feedback_path or cfg.work_dir.parent / "feedback.sqlite")
    removed = remove_stale_tmp(tmp_root)
    if removed:
        log.warning("removed_stale_upload_folders", extra={"n": removed})

    def ctx() -> service.Context:
        return index.get()

    # ------------------------------------------------------------------ handlers

    @app.errorhandler(ApiError)
    def _api_error(e: ApiError) -> tuple[Response, int]:
        return _error(e.status, e.code, e.message)

    @app.errorhandler(service.NotFoundError)
    def _not_found(e: service.NotFoundError) -> tuple[Response, int]:
        return _error(404, "not_found", "no such table, pair or family in this index")

    @app.errorhandler(UploadError)
    def _bad_upload(e: UploadError) -> tuple[Response, int]:
        return _error(400, "bad_upload", str(e))

    @app.errorhandler(HTTPException)
    def _http(e: HTTPException) -> tuple[Response, int]:
        code = e.code or 500
        names = {404: "not_found", 405: "method_not_allowed", 413: "too_large", 429: "too_many"}
        message = {
            404: "no such endpoint",
            413: f"the upload is larger than {cfg.max_upload_mb:g} MB",
        }.get(code, e.name)
        return _error(code, names.get(code, "http_error"), message)

    @app.errorhandler(Exception)
    def _unexpected(e: Exception) -> tuple[Response, int]:  # no trace, no path, no values
        log.error("api_error", extra={"error": type(e).__name__})
        return _error(500, "internal", "something went wrong on the server")

    # ------------------------------------------------------------------ routes

    def health() -> Response:
        c = ctx()
        return _ok(
            s.HealthOut(
                graph_schema_version=SCHEMA_VERSION,
                index_tables=len(c.metas),
                graph_build=c.build,
                model_loaded=cfg.scorer is not None,
            )
        )

    def stats() -> Response:
        return _ok(service.stats(ctx(), feedback_store.count()))

    def datasets() -> Response:
        raw = request.args.get("limit", str(service.DEFAULT_SEARCH_LIMIT))
        if not raw.isdigit() or int(raw) < 1:
            raise ApiError(400, "bad_request", "limit must be a whole number of at least 1")
        return _ok(service.search(ctx(), request.args.get("q", ""), int(raw)))

    def dataset(table_id: str) -> Response:
        return _ok(service.dataset_out(ctx(), table_id))

    def relatives(table_id: str) -> Response:
        return _ok(service.relatives(ctx(), table_id))

    def edge(a: str, b: str) -> Response:
        return _ok(service.edge_out(ctx(), a, b))

    def family(family_id: str) -> Response:
        return _ok(service.family_out(ctx(), family_id))

    def graph() -> Response:
        args = request.args
        kind = args.get("type", "all")
        if kind not in ("all", *service.LINK_KINDS):
            raise ApiError(400, "bad_request", "type must be parent, related, sibling or all")
        try:
            min_conf = float(args.get("min_confidence", "0"))
            fam_min = int(args.get("family_min", "1"))
        except ValueError:
            raise ApiError(
                400, "bad_request", "min_confidence and family_min must be numbers"
            ) from None
        if not (0.0 <= min_conf <= 1.0) or fam_min < 1:
            raise ApiError(400, "bad_request", "min_confidence is 0 to 1; family_min at least 1")
        return _ok(
            service.graph_out(
                ctx(),
                hub=args.get("hub", ""),
                kind=kind,
                min_confidence=min_conf,
                family_min=fam_min,
            )
        )

    def feedback() -> Response:
        try:
            fb = s.FeedbackIn.model_validate(request.get_json(silent=True))
        except ValidationError:
            raise ApiError(
                400, "bad_request", "send {a, b, verdict, shown: {edge_type, parent}}"
            ) from None
        try:
            service.check_feedback(ctx(), fb)
        except ValueError as exc:
            raise ApiError(400, "bad_request", str(exc)) from None
        try:
            feedback_store.record(fb.a, fb.b, fb.verdict, fb.shown.edge_type, fb.shown.parent)
        except TooSoonError:
            raise ApiError(
                429, "too_many", "this link was just rated; try again in a few seconds"
            ) from None
        log.info("feedback", extra={"verdict": fb.verdict})
        return _ok(s.FeedbackOut(stored=True))

    def lookup() -> Response:
        if not limiter.allow(request.remote_addr or "unknown"):
            raise ApiError(
                429, "too_many", f"at most {cfg.lookups_per_minute} lookups a minute; wait a moment"
            )
        if cfg.scorer is None:
            raise ApiError(503, "no_model", "the model is not loaded on this server")
        if "file" in request.files:
            sketch = sketch_upload(request.files["file"].stream, tmp_root, settings)
            source = "file"
        elif request.is_json:
            try:
                body = s.LookupSketchIn.model_validate(request.get_json(silent=False))
            except ValidationError:
                raise UploadError("send {'format_version': 1, 'sketch': {...}}") from None
            sketch = parse_sketch(body.sketch, settings, format_version=body.format_version)
            source = "sketch"
        else:
            raise UploadError("send a sketch as JSON, or a file in the multipart field 'file'")
        try:
            out = service.lookup(ctx(), sketch, cfg.scorer, source=source)  # type: ignore[arg-type]
        except ValueError as exc:  # e.g. a sketch with no column the index can search
            raise UploadError(f"the table cannot be searched ({type(exc).__name__})") from None
        log.info("lookup", extra={"source": source, "candidates": out.candidates_checked})
        return _ok(out)

    def openapi_json() -> Response:
        return jsonify(openapi.document())

    def docs() -> Response:
        return Response(openapi.docs_html(), mimetype="text/html")

    views: dict[str, Callable[..., Any]] = {
        "health": health,
        "stats": stats,
        "datasets": datasets,
        "dataset": dataset,
        "relatives": relatives,
        "edge": edge,
        "family": family,
        "graph": graph,
        "feedback": feedback,
        "lookup": lookup,
    }
    for r in openapi.ROUTES:
        app.add_url_rule(r.flask_rule, r.endpoint, views[r.endpoint], methods=[r.method.upper()])
    app.add_url_rule("/api/openapi.json", "openapi", openapi_json, methods=["GET"])
    app.add_url_rule("/api/docs", "docs", docs, methods=["GET"])
    dist = cfg.web_dist
    if dist is not None and (dist / "index.html").is_file():
        _serve_ui(app, dist)
    return app


def _serve_ui(app: Flask, dist: Path) -> None:
    """Serve the built UI at /: real files from ``dist``, every other non-API path gets
    ``index.html`` so the browser's router can handle it."""
    from flask import send_from_directory

    root = dist.resolve()

    def ui(path: str = "") -> Response:
        if path.startswith("api/"):
            raise service.NotFoundError(path)
        target = (root / path).resolve()
        if path and target.is_file() and root in target.parents:
            return send_from_directory(root, path)
        resp = send_from_directory(root, "index.html")
        resp.headers["Cache-Control"] = "no-cache"
        return resp

    app.add_url_rule("/", "ui_root", ui, methods=["GET"])
    app.add_url_rule("/<path:path>", "ui", ui, methods=["GET"])


def default_config(work_dir: Path | None = None) -> ApiConfig:
    """The real server: the crawl index and the frozen model (checked by hash, D-048)."""
    from datasetdna.bundle import FrozenBundleError
    from datasetdna.cli import frozen_scorer

    settings = load_settings()
    folder = work_dir or Path(os.environ.get("DATASETDNA_INDEX", settings.data_cache_dir / "crawl"))
    try:
        scorer: service.Scorer | None = frozen_scorer()
    except (FileNotFoundError, ValueError, AssertionError, FrozenBundleError) as exc:
        log.warning("model_not_loaded", extra={"error": type(exc).__name__})
        scorer = None
    dist = Path(__file__).resolve().parents[2] / "web" / "dist"
    return ApiConfig(work_dir=folder, scorer=scorer, settings=settings, web_dist=dist)
