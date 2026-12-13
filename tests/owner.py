"""Helpers for contract tests of OWNER modules (Builder Mode).

Contract tests for a module the owner has not written yet are *skipped* with a
clear reason, so CI stays green while the work is pending. ``make test-owner``
sets ``DATASETDNA_STRICT_OWNER=1``, which turns a missing module into a failure,
so the owner sees the real red/green state. See docs/DECISIONS.md D-005.
"""

from __future__ import annotations

import importlib
import importlib.util
import os
from types import ModuleType

import pytest

STRICT_ENV = "DATASETDNA_STRICT_OWNER"


def owner_module_exists(name: str) -> bool:
    try:
        return importlib.util.find_spec(name) is not None
    except ModuleNotFoundError:
        return False


def import_owner_module(name: str) -> ModuleType:
    """Import an OWNER module, or skip (fail in strict mode) if it does not exist yet.

    Call at module level in a test file that is marked ``pytest.mark.owner_pending``.
    Only a *missing* module is skipped. If the module exists but fails to import,
    the real error is raised so it is never hidden.
    """
    if not owner_module_exists(name):
        reason = f"OWNER module {name!r} not yet written"
        if os.environ.get(STRICT_ENV) == "1":
            pytest.fail(reason, pytrace=False)
        pytest.skip(reason, allow_module_level=True)
    return importlib.import_module(name)
