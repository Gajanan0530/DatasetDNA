"""Phase 4 golden check: the frozen bundle's predictions on the five golden tables.

The golden tables are synthetic test fixtures (`tests/golden/generate.py`), so their
names (A to E) are safe to record. Writes `results/phase4_golden.json`: for each
pair of A with B, C, D and E, the calibrated related chance, edge chances, direction
and direction chance, plus the SHA-256 of the bundle used. Aggregates only.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from collections.abc import Sequence
from typing import Any

from datasetdna.config import load_settings
from datasetdna.models import train as tr
from datasetdna.models.relation import EDGE_TYPES
from datasetdna.results import stamp, write_result
from tests.golden.generate import build_golden
from tests.golden.test_golden_phase4 import _sketch, features

RESULT_NAME = "phase4_golden"
SPEC = {
    "B": "PARENT_OF, A is parent",
    "C": "low (false friend)",
    "D": "PARENT_OF, A is parent",
    "E": "low (unrelated)",
}


def run() -> dict[str, Any]:
    path = load_settings().data_cache_dir / "models" / "phase4_bundle.pkl"
    bundle = tr.load(path)
    sk = {name: _sketch(df) for name, df in build_golden().tables.items()}
    pairs = {}
    for other, expected in SPEC.items():
        p = tr.predict(bundle, features(sk, "A", other))
        pairs[f"A-{other}"] = {
            "spec_expects": expected,
            "p_related": round(float(p.p_related[0]), 4),
            "p_edge": {t: round(float(p.p_edge[0, i]), 4) for i, t in enumerate(EDGE_TYPES)},
            "direction": p.direction[0],
            "p_a_is_parent": round(float(p.p_direction[0]), 4),
        }
    return {
        "bundle_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "threshold": bundle.threshold,
        "pairs": pairs,
    }


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0] if __doc__ else None)
    parser.add_argument("--no-write", action="store_true")
    args = parser.parse_args(argv)
    provenance = stamp()
    result = run()
    if args.no_write:
        print(json.dumps(result, indent=2))
    else:
        print(write_result(RESULT_NAME, result, provenance=provenance))


if __name__ == "__main__":
    main()
