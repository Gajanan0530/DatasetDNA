from __future__ import annotations

import pytest

from tests.owner import STRICT_ENV, import_owner_module, owner_module_exists


def test_existing_module_is_imported() -> None:
    mod = import_owner_module("datasetdna.config")
    assert hasattr(mod, "Settings")


def test_missing_module_is_skipped(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(STRICT_ENV, raising=False)
    with pytest.raises(pytest.skip.Exception, match="not yet written"):
        import_owner_module("datasetdna.does_not_exist")


def test_missing_module_fails_in_strict_mode(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(STRICT_ENV, "1")
    with pytest.raises(pytest.fail.Exception, match="not yet written"):
        import_owner_module("datasetdna.does_not_exist")


def test_missing_parent_package() -> None:
    assert owner_module_exists("no_such_pkg.mod") is False
