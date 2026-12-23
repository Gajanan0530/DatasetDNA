"""Real dataset families for the Phase 6 validation: load, check and pair them.

The list lives in ``benchmark/real_families.yaml`` (metadata only). It is the ground truth
of the real-family test, so loading it checks it hard: a bad entry raises, it is never
skipped. See D-056 for the rules.
"""

from __future__ import annotations

import itertools
import json
import re
from collections.abc import Mapping
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, Field, field_validator

from benchmark.manifest import MANIFEST_ROOT
from datasetdna.models.relation import LABELS

FAMILIES_PATH = Path(__file__).with_name("real_families.yaml")
EVIDENCE_CODES = frozenset({"issue167", "same_name", "source_link", "pmlb_upload", "local"})
MEMBER_RE = re.compile(r"^(openml|uci):[1-9][0-9]*$")

LeakageGroup = Literal["train_val", "test", "unseen"]
LEAKAGE_GROUPS: tuple[LeakageGroup, ...] = ("train_val", "test", "unseen")


class Derivation(BaseModel):
    """A documented parent -> child step. The only pairs whose direction is scored."""

    parent: str
    child: str
    label: str | None = None
    source: str = Field(min_length=10)

    @field_validator("label")
    @classmethod
    def _known_label(cls, v: str | None) -> str | None:
        if v is not None and v not in LABELS:
            raise ValueError(f"label {v!r} is not one of {LABELS}")
        return v


class Family(BaseModel):
    id: str
    evidence: list[str] = Field(min_length=1)
    members: list[str] = Field(min_length=2)
    derivations: list[Derivation] = Field(default_factory=list)

    @field_validator("evidence")
    @classmethod
    def _known_evidence(cls, v: list[str]) -> list[str]:
        bad = sorted(set(v) - EVIDENCE_CODES)
        if bad:
            raise ValueError(f"unknown evidence codes {bad}")
        return v

    @field_validator("members")
    @classmethod
    def _member_ids(cls, v: list[str]) -> list[str]:
        bad = [m for m in v if not MEMBER_RE.match(m)]
        if bad:
            raise ValueError(f"bad member ids {bad}")
        if len(set(v)) != len(v):
            raise ValueError("a member is listed twice")
        return v

    def pairs(self) -> list[tuple[str, str]]:
        """Every unordered pair of members, each sorted, in a fixed order."""
        return sorted(tuple(sorted(p)) for p in itertools.combinations(self.members, 2))  # type: ignore[misc]


class Excluded(BaseModel):
    members: list[str] = Field(min_length=1)
    reason: str = Field(min_length=10)


class RealFamilies(BaseModel):
    version: int
    families: list[Family]
    excluded: list[Excluded] = Field(default_factory=list)

    def members(self) -> list[str]:
        return sorted(m for f in self.families for m in f.members)

    def family_of(self) -> dict[str, str]:
        return {m: f.id for f in self.families for m in f.members}

    def documented_pairs(self) -> set[tuple[str, str]]:
        return {p for f in self.families for p in f.pairs()}


def check(fams: RealFamilies) -> None:
    """Raise on anything that would make the ground truth ambiguous."""
    ids = [f.id for f in fams.families]
    if len(set(ids)) != len(ids):
        raise ValueError("two families share an id")
    seen: dict[str, str] = {}
    for f in fams.families:
        for m in f.members:
            if m in seen:
                raise ValueError(f"{m} is in two families: {seen[m]} and {f.id}")
            seen[m] = f.id
        for d in f.derivations:
            if d.parent == d.child:
                raise ValueError(f"{f.id}: a derivation has the same parent and child")
            for end in (d.parent, d.child):
                if end not in f.members:
                    raise ValueError(f"{f.id}: derivation table {end} is not a member")
    for ex in fams.excluded:
        both = sorted(set(ex.members) & set(seen))
        if both:
            raise ValueError(f"excluded tables are also family members: {both}")


def load_families(path: Path = FAMILIES_PATH) -> RealFamilies:
    fams = RealFamilies.model_validate(yaml.safe_load(path.read_text(encoding="utf-8")))
    check(fams)
    return fams


# --------------------------------------------------------------------------- leakage


def load_base_split(manifest_version: str = "v2") -> dict[str, str]:
    """Benchmark split (train / val / test) of each OpenML base table."""
    path = MANIFEST_ROOT / manifest_version / "manifest.json"
    split: dict[str, str] = json.loads(path.read_text(encoding="utf-8"))["base_split"]
    return split


def leakage_group(members: list[str], base_split: Mapping[str, str]) -> LeakageGroup:
    """Which part of the frozen model's data a family touches (D-055).

    ``train_val``: a member was a train or val base, so the model saw its values.
    ``test``: a member was a test base (seen only in the single Phase 5 test run).
    ``unseen``: no member is a benchmark base.
    """
    splits = {base_split[m] for m in members if m in base_split}
    if splits & {"train", "val"}:
        return "train_val"
    if "test" in splits:
        return "test"
    return "unseen"
