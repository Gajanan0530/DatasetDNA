"""Tests for eval/tracking.py: offline only, aggregates only, no network."""

from __future__ import annotations

import os
import socket
import sys
import types
from pathlib import Path
from typing import Any

import pytest

from eval import tracking

LOOPBACK = {"127.0.0.1", "::1", "localhost"}


def test_flatten_keeps_scalars_only() -> None:
    d = {"a": 1, "b": {"c": 0.5, "d": None, "e": [1, 2]}, "f": "x", "g": True}
    assert tracking.flatten(d) == {"a": 1, "b/c": 0.5, "f": "x", "g": True}


class _FakeRun:
    def __init__(self, directory: str) -> None:
        self.summary: dict[str, Any] = {}
        self.dir = str(Path(directory) / "run-x" / "files")
        self.finished = False

    def finish(self) -> None:
        self.finished = True


def test_log_run_forces_offline(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    calls: dict[str, Any] = {}
    fake = types.ModuleType("wandb")

    def init(**kw: Any) -> _FakeRun:
        calls.update(kw)
        calls["env_mode"] = os.environ.get("WANDB_MODE")
        run = _FakeRun(kw["dir"])
        calls["run"] = run
        return run

    fake.init = init  # type: ignore[attr-defined]
    fake.Settings = lambda **kw: kw  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "wandb", fake)
    monkeypatch.setattr(tracking, "wandb_dir", lambda: tmp_path)
    monkeypatch.delenv("WANDB_MODE", raising=False)
    tracking.log_run("r1", {"seed": 1}, {"related": {"f1": 0.9}})
    assert calls["mode"] == "offline" and calls["env_mode"] == "offline"
    assert calls["settings"]["mode"] == "offline"
    assert calls["config"] == {"seed": 1}
    assert calls["run"].summary == {"related/f1": 0.9}
    assert calls["run"].finished


def test_real_wandb_writes_locally_without_network(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    pytest.importorskip("wandb")

    real_connect = socket.socket.connect

    def no_network(self: socket.socket, address: Any) -> Any:
        # W&B talks to its own local helper: over a Unix socket on Linux and macOS, over
        # TCP to localhost on Windows. Anything else is network.
        local = self.family == getattr(socket, "AF_UNIX", None) or (
            isinstance(address, tuple) and str(address[0]) in LOOPBACK
        )
        if not local:
            raise AssertionError(f"network access attempted: {address!r}")
        return real_connect(self, address)

    monkeypatch.setattr(tracking, "wandb_dir", lambda: tmp_path)
    monkeypatch.setattr(socket.socket, "connect", no_network)
    run_dir = tracking.log_run("offline-check", {"seed": 2}, {"metric": 0.5})
    assert run_dir.exists()
    assert str(run_dir).startswith(str(tmp_path))
