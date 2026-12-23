"""Phase 6: precision@K from the owner's hand check of the top predicted edges (D-058).

    uv run python -m eval.phase6_hand_check

Reads `benchmark/hand_check.yaml` (the owner's verdicts). Precision counts `yes` as right
and `no` as wrong. `unsure` is reported apart and never counted as right: the main
number leaves it out, and a strict number counts it as wrong. The interval is a Wilson
95% interval (each edge is its own pair of tables, so there is no group to resample).
"""

from __future__ import annotations

import argparse
import math
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, field_validator

from datasetdna.logging import configure_logging
from datasetdna.results import stamp, write_result
from eval import phase6_real_families as p6

RESULT_NAME = "phase6_hand_check"
VERDICTS = ("yes", "no", "unsure")


class Verdict(BaseModel):
    a: str
    b: str
    related: str | None
    parent: str | None = None
    note: str = ""

    @field_validator("related", mode="before")
    @classmethod
    def _yaml_booleans(cls, v: object) -> object:
        # YAML 1.1 reads a bare yes / no as a boolean.
        if v is True:
            return "yes"
        if v is False:
            return "no"
        return v

    @field_validator("related")
    @classmethod
    def _known(cls, v: str | None) -> str | None:
        if v is not None and v not in VERDICTS:
            raise ValueError(f"related must be one of {VERDICTS}, got {v!r}")
        return v


def load_verdicts(path: Path = p6.HAND_CHECK_YAML) -> list[Verdict]:
    body: dict[str, Any] = yaml.safe_load(path.read_text(encoding="utf-8"))
    out = [Verdict.model_validate(e) for e in body.get("edges", [])]
    for v in out:
        if v.parent is not None and v.parent not in (v.a, v.b):
            raise ValueError(f"{v.a}|{v.b}: parent {v.parent} is neither table")
    return out


def wilson(k: int, n: int, z: float = 1.959963984540054) -> tuple[float | None, float | None]:
    if n == 0:
        return None, None
    p = k / n
    den = 1 + z * z / n
    mid = (p + z * z / (2 * n)) / den
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return round(mid - half, 4), round(mid + half, 4)


def precision_at_k(verdicts: Sequence[Verdict]) -> dict[str, Any]:
    pending = sum(v.related is None for v in verdicts)
    if pending:
        raise ValueError(f"{pending} edges have no verdict yet")
    yes = sum(v.related == "yes" for v in verdicts)
    no = sum(v.related == "no" for v in verdicts)
    unsure = sum(v.related == "unsure" for v in verdicts)
    judged = yes + no
    lo, hi = wilson(yes, judged)
    slo, shi = wilson(yes, len(verdicts))
    return {
        "k": len(verdicts),
        "yes": yes,
        "no": no,
        "unsure": unsure,
        "precision_judged": round(yes / judged, 4) if judged else None,
        "precision_judged_ci95": [lo, hi],
        "precision_strict": round(yes / len(verdicts), 4) if verdicts else None,
        "precision_strict_ci95": [slo, shi],
        "with_parent": sum(v.parent is not None for v in verdicts),
    }


def check_matches_sheet(verdicts: Sequence[Verdict], md: str) -> None:
    """The verdict file must judge exactly the edges on the generated sheet."""
    for v in verdicts:
        if f"{v.a} and {v.b}" not in md:
            raise ValueError(f"{v.a}|{v.b} is not on docs/HAND_CHECK.md")


def main(argv: Sequence[str] | None = None) -> None:
    argparse.ArgumentParser(description=__doc__).parse_args(argv)
    configure_logging()
    verdicts = load_verdicts()
    check_matches_sheet(verdicts, p6.HAND_CHECK_MD.read_text(encoding="utf-8"))
    payload = precision_at_k(verdicts)
    write_result(RESULT_NAME, payload, provenance=stamp())
    print(payload)


if __name__ == "__main__":
    main()
