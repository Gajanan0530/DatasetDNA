"""The OpenAPI 3.1 document, built from the Pydantic schemas (D-072: no extra library).

``ROUTES`` is the single list of documented operations. ``app.py`` registers exactly
these, and a contract test fails if a Flask route is missing from it or the other way
round, so the document cannot drift from the server.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from pydantic import BaseModel
from pydantic.json_schema import models_json_schema

from datasetdna.api import schemas as s


@dataclass(frozen=True)
class Param:
    name: str
    where: str  # path | query
    type: str = "string"
    description: str = ""
    required: bool = True


@dataclass(frozen=True)
class Route:
    method: str
    path: str  # OpenAPI style: /api/datasets/{table_id}
    endpoint: str  # Flask endpoint name
    summary: str
    response: type[BaseModel]
    params: tuple[Param, ...] = ()
    errors: tuple[int, ...] = ()
    body: str = ""  # "" | lookup | feedback

    @property
    def flask_rule(self) -> str:
        rule = self.path
        for p in self.params:
            if p.where == "path":
                rule = rule.replace("{" + p.name + "}", f"<path:{p.name}>")
        return rule


TABLE_ID = Param("table_id", "path", description="a table id such as openml:62")
ROUTES: tuple[Route, ...] = (
    Route("get", "/api/health", "health", "Is the server up, and what is loaded", s.HealthOut),
    Route("get", "/api/stats", "stats", "What the index holds", s.StatsOut),
    Route(
        "get",
        "/api/datasets",
        "datasets",
        "Search tables by id or name",
        s.DatasetListOut,
        (
            Param("q", "query", description="text in the id or name", required=False),
            Param("limit", "query", "integer", "at most 200 (default 20)", required=False),
        ),
        (400,),
    ),
    Route(
        "get",
        "/api/datasets/{table_id}",
        "dataset",
        "One table's metadata",
        s.DatasetOut,
        (TABLE_ID,),
        (404,),
    ),
    Route(
        "get",
        "/api/datasets/{table_id}/relatives",
        "relatives",
        "Parents, children, siblings and related tables",
        s.RelativesOut,
        (TABLE_ID,),
        (404,),
    ),
    Route(
        "get",
        "/api/edges/{a}/{b}",
        "edge",
        "The verdict on a pair, its evidence, column mapping and why it points that way",
        s.EdgeOut,
        (Param("a", "path"), Param("b", "path")),
        (404,),
    ),
    Route(
        "get",
        "/api/families/{family_id}",
        "family",
        "A family: members, roots and links",
        s.FamilyOut,
        (Param("family_id", "path"),),
        (404,),
    ),
    Route(
        "get",
        "/api/graph",
        "graph",
        "The whole lineage graph for the map, after filters",
        s.GraphOut,
        (
            Param("hub", "query", description="only this hub", required=False),
            Param("type", "query", description="parent, related, sibling or all", required=False),
            Param("min_confidence", "query", "number", "0 to 1 (default 0)", required=False),
            Param(
                "family_min", "query", "integer", "smallest family size (default 1)", required=False
            ),
        ),
        (400,),
    ),
    Route(
        "post",
        "/api/feedback",
        "feedback",
        "Rate a link: right, wrong or not sure. Stores the pair, what was shown and the click.",
        s.FeedbackOut,
        errors=(400, 404, 429),
        body="feedback",
    ),
    Route(
        "post",
        "/api/lookup",
        "lookup",
        "Where your table would sit. Send a local sketch (JSON) or a CSV, TSV or Parquet "
        "file (multipart field 'file'). Nothing is kept.",
        s.LookupOut,
        errors=(400, 413, 503),
        body="lookup",
    ),
)

_MODELS: tuple[type[BaseModel], ...] = (
    *{r.response for r in ROUTES},
    s.ErrorOut,
    s.LookupSketchIn,
    s.FeedbackIn,
)
_REF = "#/components/schemas/{model}"


def _ref(model: type[BaseModel]) -> dict[str, str]:
    return {"$ref": _REF.format(model=model.__name__)}


def _json(model: type[BaseModel]) -> dict[str, Any]:
    return {"application/json": {"schema": _ref(model)}}


def _operation(r: Route) -> dict[str, Any]:
    op: dict[str, Any] = {
        "operationId": r.endpoint,
        "summary": r.summary,
        "responses": {"200": {"description": "OK", "content": _json(r.response)}},
    }
    for code in r.errors:
        op["responses"][str(code)] = {"description": "error", "content": _json(s.ErrorOut)}
    if r.params:
        op["parameters"] = [
            {
                "name": p.name,
                "in": p.where,
                "required": p.required or p.where == "path",
                "description": p.description,
                "schema": {"type": p.type},
            }
            for p in r.params
        ]
    if r.body == "feedback":
        op["requestBody"] = {"required": True, "content": _json(s.FeedbackIn)}
    if r.body == "lookup":
        op["requestBody"] = {
            "required": True,
            "content": {
                **_json(s.LookupSketchIn),
                "multipart/form-data": {
                    "schema": {
                        "type": "object",
                        "required": ["file"],
                        "properties": {"file": {"type": "string", "format": "binary"}},
                    }
                },
            },
        }
    return op


def document() -> dict[str, Any]:
    _, defs = models_json_schema(
        [(m, "serialization") for m in sorted(_MODELS, key=lambda m: m.__name__)],
        ref_template=_REF,
    )
    paths: dict[str, dict[str, Any]] = {}
    for r in ROUTES:
        paths.setdefault(r.path, {})[r.method] = _operation(r)
    return {
        "openapi": "3.1.0",
        "info": {
            "title": "DatasetDNA API",
            "version": s.API_VERSION,
            "description": (
                "Lineage of public tabular datasets from their contents. Responses hold "
                "metadata, probabilities, column names and aggregate evidence only, never "
                "cell values."
            ),
        },
        "paths": paths,
        "components": {"schemas": defs.get("$defs", {})},
    }


def docs_html() -> str:
    """A plain, script-free page listing the operations (no CDN)."""
    rows = "\n".join(
        f"<tr><td><code>{r.method.upper()}</code></td><td><code>{r.path}</code></td>"
        f"<td>{r.summary}</td><td><code>{r.response.__name__}</code></td></tr>"
        for r in ROUTES
    )
    return (
        "<!DOCTYPE html><html lang='en'><head><meta charset='utf-8'>"
        "<title>DatasetDNA API</title><style>body{font-family:system-ui,sans-serif;"
        "max-width:60rem;margin:2rem auto;padding:0 1rem}table{border-collapse:collapse}"
        "td,th{border-bottom:1px solid #ddd;padding:.4rem .6rem;text-align:left}</style>"
        "</head><body><h1>DatasetDNA API</h1><p>Machine-readable document: "
        "<a href='/api/openapi.json'>/api/openapi.json</a>. Responses never contain cell "
        "values.</p><table><thead><tr><th>Method</th><th>Path</th><th>What</th>"
        f"<th>Returns</th></tr></thead><tbody>{rows}</tbody></table></body></html>"
    )
