"""Salted, one-way hashing of canonical values.

Contract: docs/contracts/hashing-contract.md (v1.1).

Design choices:
1. Every value is written as exact bytes first (``encode_value``), with a
   type tag ahead of a colon, so ``1``, ``1.0`` and ``np.int64(1)`` hash
   identically while ``1``, ``"1"`` and ``True`` never collide. Python bools
   are checked before numbers, since ``bool`` is a subclass of ``int`` and
   ``True == 1``.
2. A real integer (Python or numpy, never a bool) is written as its exact
   decimal digits via ``str(int(value))`` and never touches ``float()`` at
   all, of any size. A float only stores whole numbers exactly up to
   ``2**53``, so routing an integer through ``float()`` first would lose or
   shift digits for anything larger (``2**53`` and ``2**53 + 1`` both
   became the same float before this fix). A value that is already a float
   still goes through the shortest/whole-number form below, so ``1``,
   ``1.0`` and ``np.int64(1)`` still match.
3. ``hash_column``/``hash_column_rounded`` hash each *distinct* value once
   and look the rest up, since columns usually repeat values and hashing is
   the expensive step. ``hash_column_rounded`` caches by the *raw* value,
   not the rounded one, so a repeated raw value skips ``round_to_step`` too,
   not just the hash.
4. ``round_to_step`` uses the same half-away-from-zero arithmetic as
   ``round_numeric`` in ``benchmark/mutations.py``, so a value rounded here
   is bit-for-bit the same as the benchmark's rounded value, and a parent
   hashed at a step matches a child that was actually rounded to that step.
"""

from __future__ import annotations

import hashlib
import math
import sys
from typing import Any

import numpy as np
import pandas as pd

DIGEST_BYTES = 8
MISSING_HASH = 0
STEP_MULTIPLIERS = (1, 2, 5)
DEFAULT_MAX_LEVELS = 12


def hash_bytes(data: bytes, salt: str) -> int:
    """Salted BLAKE2b of ``data``, as an int in ``1 .. 2**64 - 1``."""
    salt_bytes = salt.encode("utf-8")
    if not salt_bytes or len(salt_bytes) > 64:
        raise ValueError("salt must be 1 to 64 bytes in UTF-8")
    digest = hashlib.blake2b(data, digest_size=DIGEST_BYTES, key=salt_bytes).digest()
    value = int.from_bytes(digest, "big")
    return value or 1


def number_text(value: int | float) -> str:  # noqa: PYI041
    """The one canonical text form of a number.

    ``int`` and ``float`` are kept distinct on purpose, unlike the usual
    numeric-tower convention: this function's whole job is to treat a real
    integer differently from a float of the same value, so collapsing the
    annotation to ``float`` would misdescribe it.
    """
    if isinstance(value, int | np.integer) and not isinstance(value, bool | np.bool_):
        return str(int(value))
    x = float(value)
    if math.isnan(x) or math.isinf(x):
        raise ValueError(f"number_text requires a finite number, got {value!r}")
    if x == 0:
        return "0"
    if x == math.trunc(x) and abs(x) < 2**53:
        return str(int(x))
    return repr(x)


def encode_value(value: object) -> bytes:
    """The exact bytes that get hashed for one value."""
    if value is None or value is pd.NA:
        raise ValueError(f"encode_value received a missing value: {value!r}")
    if isinstance(value, bool | np.bool_):
        return b"b:1" if value else b"b:0"
    if isinstance(value, np.integer):
        return b"n:" + number_text(int(value)).encode("utf-8")
    if isinstance(value, np.floating):
        return b"n:" + number_text(float(value)).encode("utf-8")
    if isinstance(value, int | float):
        return b"n:" + number_text(value).encode("utf-8")
    if isinstance(value, str):
        return b"s:" + value.encode("utf-8")
    raise TypeError(f"encode_value does not support {type(value)!r}")


def hash_value(value: object, salt: str) -> int:
    """Salted, one-way hash of a single value."""
    return hash_bytes(encode_value(value), salt)


def step_decimals(step: float) -> int:
    """The number of decimal places in ``repr(float(step))``."""
    text = repr(float(step))
    if "e" in text or "E" in text:
        mantissa, exponent_str = text.lower().split("e")
        exponent = int(exponent_str)
        mantissa_decimals = len(mantissa.split(".")[1]) if "." in mantissa else 0
        return max(0, mantissa_decimals - exponent)
    if "." not in text:
        return 0
    return len(text.split(".")[1].rstrip("0"))


def round_to_step(x: float, step: float) -> float:
    """Round ``x`` to the nearest multiple of ``step``, half away from zero."""
    if not (math.isfinite(step) and step > 0):
        raise ValueError(f"step must be a finite number above 0, got {step!r}")
    if not math.isfinite(x):
        raise ValueError(f"x must be a finite number, got {x!r}")

    scaled = x / step
    r = float(np.sign(scaled) * np.floor(np.abs(scaled) + 0.5))
    product = r * step
    decimals = step_decimals(step)
    if decimals <= sys.float_info.max_10_exp:
        result = float(np.round(product, decimals))
    else:
        # `step` is subnormal enough that `10 ** decimals` itself would
        # overflow to infinity, and `np.round` then divides infinity by
        # infinity, which is NaN. The snap to `decimals` places only exists
        # to erase binary floating-point noise from the multiply above
        # (3 * 0.1 == 0.30000000000000004). At this magnitude there is no
        # finite decimal form left to snap to, and the unsnapped product is
        # already as precise as a float64 can represent, so it is the
        # answer.
        result = product
    if result == 0.0:
        return 0.0
    return result


def resolution_ladder(
    decimals: int, max_abs: float, max_levels: int = DEFAULT_MAX_LEVELS
) -> tuple[float, ...]:
    """The rounding steps a numeric column is also hashed at."""
    if decimals < 0:
        raise ValueError(f"decimals must be >= 0, got {decimals!r}")
    if max_levels < 0:
        raise ValueError(f"max_levels must be >= 0, got {max_levels!r}")
    if not math.isfinite(max_abs) or max_abs < 0:
        raise ValueError(f"max_abs must be a finite number >= 0, got {max_abs!r}")

    lower = 10.0**-decimals
    if max_levels == 0 or max_abs <= lower:
        return ()

    k_min = math.floor(math.log10(lower)) - 2
    k_max = math.ceil(math.log10(max_abs)) + 2

    candidates: set[float] = set()
    for k in range(k_min, k_max + 1):
        for m in STEP_MULTIPLIERS:
            s = float(f"{m}e{k}")
            if lower < s <= max_abs:
                candidates.add(s)

    return tuple(sorted(candidates)[:max_levels])


def hash_column(values: pd.Series, salt: str) -> np.ndarray:
    """Hash each value of a cleaned/canonical column, in row order."""
    out = np.zeros(len(values), dtype=np.uint64)
    missing = values.isna().to_numpy()
    cache: dict[Any, int] = {}
    for i, value in enumerate(values):
        if missing[i]:
            continue
        if value not in cache:
            cache[value] = hash_value(value, salt)
        out[i] = cache[value]
    return out


def hash_column_rounded(values: pd.Series, step: float, salt: str) -> np.ndarray:
    """Like ``hash_column``, but each value is rounded to ``step`` first."""
    dtype_str = str(values.dtype)
    if dtype_str not in ("Int64", "float64"):
        raise TypeError(f"hash_column_rounded requires Int64 or float64, got {dtype_str!r}")

    out = np.zeros(len(values), dtype=np.uint64)
    missing = values.isna().to_numpy()
    cache: dict[float, int] = {}
    for i, value in enumerate(values):
        if missing[i]:
            continue
        raw = float(value)
        if raw not in cache:
            rounded = round_to_step(raw, step)
            cache[raw] = hash_value(rounded, salt)
        out[i] = cache[raw]
    return out
