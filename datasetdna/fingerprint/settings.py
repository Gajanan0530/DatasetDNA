"""The fingerprint settings chosen in the config (assistant file, D-031).

Turns ``Settings.fingerprint`` (a design name and a budget) into the owner's
``FingerprintSettings``, using the D1/D2/D3 presets from ``table_sketch.py``.
"""

from __future__ import annotations

from dataclasses import replace

from datasetdna.config import Settings, load_settings
from datasetdna.fingerprint.table_sketch import D1, D2, D3, FingerprintSettings

PRESETS: dict[str, FingerprintSettings] = {"D1": D1, "D2": D2, "D3": D3}


def chosen_settings(settings: Settings | None = None) -> FingerprintSettings:
    """The design and budget from the config, as ``FingerprintSettings``."""
    choice = (settings or load_settings()).fingerprint
    return replace(PRESETS[choice.design], budget_bytes=choice.budget_kib * 1024)
