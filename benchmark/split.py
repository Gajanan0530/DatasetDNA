"""Group-aware benchmark splits: whole families go to train, val or test, never single pairs.

The split is decided per family BEFORE any pair is built, so no pair can straddle splits.
Families are put in a fixed pseudo-random order (a hash of the family id and a split salt),
then filled into train, val and test until each holds its share of base TABLES. This keeps
the shares close to 70/15/15 even though families differ in size.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

from benchmark.base_tables import Registry
from benchmark.recipes import stable_int

SPLITS = ("train", "val", "test")
DEFAULT_FRACTIONS: Mapping[str, float] = {"train": 0.70, "val": 0.15, "test": 0.15}


def assign_family_splits(
    family_sizes: Mapping[str, int],
    *,
    salt: str = "split-v1",
    fractions: Mapping[str, float] = DEFAULT_FRACTIONS,
) -> dict[str, str]:
    """Map each family id to "train", "val" or "test".

    ``family_sizes`` maps family id to its number of base tables. Deterministic: the same
    input and salt give the same answer, whatever the input order.
    """
    if set(fractions) != set(SPLITS) or abs(sum(fractions.values()) - 1.0) > 1e-9:
        raise ValueError("fractions must cover train, val, test and sum to 1")
    order = sorted(family_sizes, key=lambda f: (stable_int(salt, f), f))
    total = sum(family_sizes.values())
    bounds = [fractions["train"] * total, (fractions["train"] + fractions["val"]) * total]
    out: dict[str, str] = {}
    filled = 0
    for fam in order:
        # A family goes where its first table would fall, so shares stay close to target.
        if filled < bounds[0]:
            out[fam] = "train"
        elif filled < bounds[1]:
            out[fam] = "val"
        else:
            out[fam] = "test"
        filled += family_sizes[fam]
    return out


def split_of_tables(registry: Registry, *, salt: str = "split-v1") -> dict[str, str]:
    """Map each base table id to its split, through its family."""
    fams = registry.families()
    fam_split = assign_family_splits({f: len(ms) for f, ms in fams.items()}, salt=salt)
    return {t.id: fam_split[t.family_id] for t in registry.tables}


def check_no_family_leak(pairs: Sequence[tuple[str, Sequence[str]]]) -> None:
    """Raise if any family appears in more than one split. Input: (split, family_ids)."""
    seen: dict[str, str] = {}
    for split, fams in pairs:
        for f in fams:
            if seen.setdefault(f, split) != split:
                raise AssertionError(f"family {f} is in both {seen[f]} and {split}")
