"""Trace every measured number in the release docs to a committed result (Phase 12 gate).

The rule (D-081): a measured number may stand only in a block that links a `results/`
file, and it must equal a value in that file. A block is one table row, one list item or
one paragraph. Values are compared as printed:

* ``0.8333`` matches 0.8333; ``1,650`` matches 1650; ``83.33%`` matches 0.8333 or 83.33.
* A shorter print (``0.83`` for 0.8333) is allowed only if the block says ``rounded``.

Not measurements, and so never traced (an explicit list, not a guess): fenced and inline
code, link targets and URLs, dates, decision IDs (D-038), phase numbers, versions (v1.0,
Python 3.12), metric names (recall@10, p95) and the few counts listed in `EXEMPT`.

    uv run python -m eval.trace_numbers   # lists untraced numbers; exit 1 if any
"""

from __future__ import annotations

import json
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
DOCS = ("README.md", "docs/WRITEUP.md")  # docs/CLAIMS.md removed by the owner (D-087)

LINK = re.compile(r"results/[\w./-]+\.(?:json|md)")
NUMBER = re.compile(r"(?<![\w.@/-])-?\d[\d,]*(?:\.\d+)?%?(?![\w@/])")
STRIP = [
    re.compile(r"^\s*\d+\.\s", re.MULTILINE),  # ordered-list markers
    re.compile(r"^\|\s*\d+\s*\|", re.MULTILINE),  # a row index in a table's first cell
    re.compile(r"^#+\s*\d+(?:\.\d+)*\.?\s", re.MULTILINE),  # a numbered heading
    re.compile(r"\b\d{1,3}(?:\.\d{1,3}){3}(?::\d+)?\b"),  # IP addresses and ports
    re.compile(r"`[^`]*`"),  # inline code
    re.compile(r"\]\([^)]*\)"),  # link targets
    re.compile(r"https?://\S+"),
    re.compile(r"<!--.*?-->"),
]
EXEMPT = [
    re.compile(p)
    for p in (
        r"\b\d{4}-\d{2}-\d{2}\b",  # dates
        r"\b\d{1,2} (?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]* \d{4}\b",  # 26 Dec
        r"\bD-\d+\b",  # decision IDs
        r"\b[Pp]hases? \d+(?:\s*(?:to|-|\u2013|and)\s*\d+)?\b",
        r"\b\d+ phases\b",
        r"\bv\d+(?:\.\d+)*\b",  # versions
        r"\b(?:Python|Node|Flask|Pydantic|React) \d+(?:\.\d+)*\b",
        r"\b\d+(?:\u2013\d+)? pages\b",
        r"\bport \d+\b",
        r"\b[Ll]oop \d+\b",
        r"\b\d+ (?:OWNER|owner) (?:modules|files)\b",
        r"\b\d+ layers\b",
        r"\bTop-\d+\b|\btop-\d+\b",
        r"\b(?:[Ff]igure|[Tt]able|[Ss]ection) \d+(?:\.\d+)*\b",
        r"\b(?:CC BY|GPL|Apache)[- ]\d+(?:\.\d+)?\b",
        r"\bCC0\b",
        r"\barXiv \d+\.\d+\b",
        r"\bissue \d+\b",
        r"\b[Zz]enodo (?:record )?\d+\b",
        r"\bseed \d+\b",
    )
]
ROUNDED = re.compile(r"\brounded\b", re.IGNORECASE)


@dataclass(frozen=True)
class Untraced:
    doc: str
    line: int
    number: str
    reason: str

    def __str__(self) -> str:
        return f"{self.doc}:{self.line}: {self.number} ({self.reason})"


def blocks(text: str) -> list[tuple[int, str]]:
    """(first line number, text) per table row, list item or paragraph; code fences skipped."""
    out: list[tuple[int, str]] = []
    cur: list[str] = []
    start = 0
    fence = False

    def flush() -> None:
        if cur:
            out.append((start, "\n".join(cur)))
            cur.clear()

    for i, line in enumerate(text.splitlines(), start=1):
        s = line.strip()
        if s.startswith("```"):
            flush()
            fence = not fence
            continue
        if fence:
            continue
        if not s:
            flush()
        elif s.startswith("|") or re.match(r"([-*+]|\d+\.)\s", s) or s.startswith("#"):
            flush()
            out.append((i, line))
        else:
            if not cur:
                start = i
            cur.append(line)
    flush()
    return out


def numbers_in(block: str) -> list[str]:
    for pat in STRIP + EXEMPT:
        block = pat.sub(" ", block)
    return [m.group(0) for m in NUMBER.finditer(block)]


def values_in(path: Path) -> list[float]:
    """Every number a result holds: JSON leaves (and numbers inside strings), or Markdown text."""
    text = path.read_text(encoding="utf-8")
    found: list[float] = []

    def walk(x: Any) -> None:
        if isinstance(x, bool):
            return
        if isinstance(x, int | float):
            found.append(float(x))
        elif isinstance(x, str):
            found.extend(_parse(n) for n in NUMBER.findall(x))
        elif isinstance(x, dict):
            for k, v in x.items():
                walk(k)
                walk(v)
        elif isinstance(x, list):
            for v in x:
                walk(v)

    if path.suffix == ".json":
        walk(json.loads(text).get("result"))
    else:
        found.extend(_parse(n) for n in NUMBER.findall(text))
    return found


def _parse(printed: str) -> float:
    return float(printed.rstrip("%").replace(",", ""))


def matches(printed: str, values: list[float], rounded: bool) -> bool:
    x = _parse(printed)
    decimals = len(printed.rstrip("%").split(".")[1]) if "." in printed else 0
    scales = (1, 100) if printed.endswith("%") else (1,)  # a percent may print a share
    for v in values:
        for scale in scales:
            shown = v * scale
            if abs(shown - x) < 1e-9 * max(1.0, abs(x)):
                return True
            if rounded and round(shown, decimals) == x:
                return True
    return False


def untraced(doc: Path, root: Path) -> list[Untraced]:
    rel = doc.relative_to(root).as_posix() if doc.is_relative_to(root) else doc.name
    out: list[Untraced] = []
    cache: dict[str, list[float] | None] = {}
    for line, block in blocks(doc.read_text(encoding="utf-8")):
        nums = numbers_in(block)
        if not nums:
            continue
        links = sorted(set(LINK.findall(block)))
        if not links:
            out.extend(Untraced(rel, line, n, "no results link") for n in nums)
            continue
        pool: list[float] = []
        missing = []
        for link in links:
            if link not in cache:
                p = root / link
                cache[link] = values_in(p) if p.exists() else None
            got = cache[link]
            if got is None:
                missing.append(link)
            else:
                pool.extend(got)
        rounded = bool(ROUNDED.search(block))
        for n in nums:
            if missing and not pool:
                out.append(Untraced(rel, line, n, f"missing {missing[0]}"))
            elif not matches(n, pool, rounded):
                out.append(Untraced(rel, line, n, f"not in {', '.join(links)}"))
    return out


def main() -> None:
    found = [
        u for d in DOCS if (REPO_ROOT / d).exists() for u in untraced(REPO_ROOT / d, REPO_ROOT)
    ]
    for u in found:
        print(u)
    print(f"{len(found)} untraced numbers in {', '.join(DOCS)}")
    sys.exit(1 if found else 0)


if __name__ == "__main__":
    main()
