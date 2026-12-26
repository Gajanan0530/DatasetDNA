"""Privacy and security audit (Phase 11, D-077).

Checks, each with pass or fail and counts only (no secret, value or path of data):

* ``python_dependencies``: pip-audit on the installed environment (queries PyPI).
* ``web_dependencies``: npm audit in `web/` (queries the npm registry).
* ``code``: ruff's security rules (bandit, `S`) in check mode over the source. Findings
  are split into OWNER and ASSISTANT files (docs/OWNERSHIP.md); OWNER findings are only
  reported, never fixed by the assistant.
* ``tracked_data``: no data file (Parquet, CSV, pickle, SQLite...) is tracked by git.
* ``large_files``: no tracked file is over 5 MB.
* ``secrets``: a pattern scan of every line ever added in git history.
* ``privacy_tests``: the privacy test modules pass.
* ``crawl_index``: the Phase 8 privacy audit, rerun on this machine's crawl index.

    uv run python -m eval.phase11_security_audit
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from collections import Counter
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from datasetdna.config import REPO_ROOT, load_settings
from datasetdna.results import write_result

RESULT_NAME = "phase11_security_audit"
MAX_FILE_BYTES = 5_000_000
DATA_SUFFIXES = (".parquet", ".csv", ".tsv", ".pkl", ".pickle", ".sqlite", ".db", ".arff",
                 ".feather", ".npy", ".npz", ".xlsx", ".joblib")  # fmt: skip
# Small, hand-made fixtures that are committed on purpose (no real data).
DATA_ALLOWED = re.compile(r"^tests/fixtures/")
SOURCE_DIRS = ("datasetdna", "benchmark", "eval")
PRIVACY_TESTS = ("tests/api/test_privacy.py", "tests/unit/test_privacy_audit.py")

# Known advisories accepted with a reason (D-077). Each is still listed in the result.
ACCEPTED_VULNS: dict[str, str] = {
    "CVE-2026-137940": (
        "pillow ImageMath integer overflow. pillow is dev-only (via matplotlib, for figures); "
        "it is not in the server install or the Docker image, and ImageMath is never used. "
        "No fixed release on 2026-12-25."
    ),
}

SECRET_PATTERNS: dict[str, re.Pattern[str]] = {
    "aws_access_key": re.compile(r"AKIA[0-9A-Z]{16}"),
    "github_token": re.compile(r"\bgh[pousr]_[A-Za-z0-9]{36,}"),
    "api_key_sk": re.compile(r"\bsk-(?:ant-)?[A-Za-z0-9_-]{24,}"),
    "slack_token": re.compile(r"\bxox[abprs]-[A-Za-z0-9-]{10,}"),
    "google_api_key": re.compile(r"\bAIza[0-9A-Za-z_-]{35}"),
    "private_key": re.compile(r"-----BEGIN (?:RSA |EC |DSA |OPENSSH )?PRIVATE KEY-----"),
    "assigned_secret": re.compile(
        r"(?i)\b(?:api[_-]?key|secret|token|passw(?:or)?d)\b\s*[:=]\s*['\"][A-Za-z0-9/+_\-]{16,}['\"]"
    ),
}


def run(cmd: Sequence[str], cwd: Path = REPO_ROOT) -> subprocess.CompletedProcess[str]:
    return subprocess.run(list(cmd), cwd=cwd, capture_output=True, text=True, check=False)


# The 19 files the owner wrote by hand, as listed when the audit ran (D-089): used when
# docs/OWNERSHIP.md is not in the repository.
OWNER_FILES = frozenset(
    {
        "benchmark/mutations.py",
        "datasetdna/align/column_matcher.py",
        "datasetdna/align/transforms.py",
        "datasetdna/canonical/canonicalize.py",
        "datasetdna/canonical/types.py",
        "datasetdna/crawl/checkpoint.py",
        "datasetdna/features/pair_features.py",
        "datasetdna/fingerprint/column_sketch.py",
        "datasetdna/fingerprint/hashing.py",
        "datasetdna/fingerprint/row_sketch.py",
        "datasetdna/fingerprint/table_sketch.py",
        "datasetdna/graph/builder.py",
        "datasetdna/graph/families.py",
        "datasetdna/index/lsh.py",
        "datasetdna/models/calibrate.py",
        "datasetdna/models/direction.py",
        "datasetdna/models/relation.py",
        "datasetdna/models/train.py",
        "eval/metrics.py",
    }
)


def owner_files(ownership: Path = REPO_ROOT / "docs" / "OWNERSHIP.md") -> set[str]:
    """The OWNER rows of the ownership table if it exists, otherwise OWNER_FILES."""
    if not ownership.is_file():
        return set(OWNER_FILES)
    rows = re.findall(r"^\| `([^`]+)` \| OWNER \|", ownership.read_text("utf-8"), re.M)
    return set(rows)


def tracked() -> list[str]:
    return run(["git", "ls-files"]).stdout.splitlines()


# --------------------------------------------------------------------------- checks


def python_dependencies() -> dict[str, Any]:
    out = run([sys.executable, "-m", "pip_audit", "--skip-editable", "-f", "json",
               "--progress-spinner", "off"])  # fmt: skip
    try:
        body = json.loads(out.stdout)
    except json.JSONDecodeError:
        return {"pass": False, "error": out.stderr.strip()[-300:]}
    deps = body.get("dependencies", body if isinstance(body, list) else [])
    found = {d["name"]: [v["id"] for v in d.get("vulns", [])] for d in deps if d.get("vulns")}
    open_ = {k: [i for i in v if i not in ACCEPTED_VULNS] for k, v in found.items()}
    open_ = {k: v for k, v in open_.items() if v}
    accepted = {i: ACCEPTED_VULNS[i] for v in found.values() for i in v if i in ACCEPTED_VULNS}
    return {"pass": not open_, "packages": len(deps), "vulnerable": open_, "accepted": accepted}


def web_dependencies() -> dict[str, Any]:
    out = run(["npm", "audit", "--json"], cwd=REPO_ROOT / "web")
    try:
        meta = json.loads(out.stdout)["metadata"]
    except (json.JSONDecodeError, KeyError):
        return {"pass": False, "error": (out.stderr or out.stdout).strip()[-300:]}
    counts = meta["vulnerabilities"]
    return {
        "pass": counts.get("total", 0) == 0,
        "packages": meta.get("dependencies", {}).get("total"),
        "vulnerabilities": counts,
    }


def code(owners: set[str]) -> dict[str, Any]:
    out = run([sys.executable, "-m", "ruff", "check", "--select", "S", "--output-format",
               "json", "--no-fix", "--exit-zero", *SOURCE_DIRS])  # fmt: skip
    findings = json.loads(out.stdout or "[]")
    rows = []
    for f in findings:
        path = Path(f["filename"]).resolve().relative_to(REPO_ROOT).as_posix()
        rows.append({"file": path, "line": f["location"]["row"], "rule": f["code"],
                     "owner": path in owners})  # fmt: skip
    rows.sort(key=lambda r: (r["file"], r["line"]))
    return {
        "rules": "ruff S (bandit)",
        "findings": len(rows),
        "by_rule": dict(sorted(Counter(r["rule"] for r in rows).items())),
        "in_owner_files": [r for r in rows if r["owner"]],
        "in_assistant_files": [r for r in rows if not r["owner"]],
    }


def tracked_data(files: Sequence[str]) -> dict[str, Any]:
    bad = [f for f in files if f.lower().endswith(DATA_SUFFIXES) and not DATA_ALLOWED.match(f)]
    allowed = [f for f in files if f.lower().endswith(DATA_SUFFIXES) and DATA_ALLOWED.match(f)]
    return {"pass": not bad, "data_files": bad, "allowed_fixtures": len(allowed)}


def large_files(files: Sequence[str]) -> dict[str, Any]:
    big = {f: (REPO_ROOT / f).stat().st_size for f in files if (REPO_ROOT / f).is_file()}
    over = {f: n for f, n in big.items() if n > MAX_FILE_BYTES}
    largest = max(big.values(), default=0)
    return {"pass": not over, "limit_bytes": MAX_FILE_BYTES, "over": over, "largest_bytes": largest}


def scan_lines(lines: Sequence[str]) -> Counter[str]:
    hits: Counter[str] = Counter()
    for line in lines:
        for name, pat in SECRET_PATTERNS.items():
            if pat.search(line):
                hits[name] += 1
    return hits


def secrets() -> dict[str, Any]:
    log = run(["git", "log", "--all", "-p", "--no-color", "--format=commit %H"]).stdout
    commits = log.count("\ncommit ") + log.startswith("commit ")
    added = [x[1:] for x in log.splitlines() if x.startswith("+") and not x.startswith("+++")]
    # This file's own pattern definitions are not secrets.
    added = [x for x in added if "re.compile(" not in x]
    hits = scan_lines(added)
    return {"pass": not hits, "commits_scanned": commits, "lines_scanned": len(added),
            "hits_by_pattern": dict(hits)}  # fmt: skip


def privacy_tests() -> dict[str, Any]:
    present = [t for t in PRIVACY_TESTS if (REPO_ROOT / t).exists()]
    out = run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", *present])
    tail = out.stdout.strip().splitlines()[-1] if out.stdout.strip() else ""
    passed = re.search(r"(\d+) passed", tail)
    return {"pass": out.returncode == 0, "modules": present,
            "passed": int(passed.group(1)) if passed else 0, "summary": tail}  # fmt: skip


def crawl_index(folder: Path | None = None) -> dict[str, Any]:
    from eval import privacy_audit

    folder = folder or load_settings().data_cache_dir / "crawl"
    if not (folder / "last_crawl.json").exists():
        return {"pass": None, "skipped": "no crawl index on this machine"}
    out = privacy_audit.run(folder)
    return {"pass": out["pass"], "tables_indexed": out["tables_indexed"],
            "checks": {k: v["pass"] for k, v in out["checks"].items()}}  # fmt: skip


def audit() -> dict[str, Any]:
    owners = owner_files()
    files = tracked()
    checks = {
        "python_dependencies": python_dependencies(),
        "web_dependencies": web_dependencies(),
        "tracked_data": tracked_data(files),
        "large_files": large_files(files),
        "secrets": secrets(),
        "privacy_tests": privacy_tests(),
        "crawl_index": crawl_index(),
    }
    gate = [c["pass"] for c in checks.values() if c.get("pass") is not None]
    return {
        "pass": all(gate),
        "checks": checks,
        "code": code(owners),  # findings to review, not a pass or fail gate
        "tracked_files": len(files),
    }


def main(argv: Sequence[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=(__doc__ or "").split("\n")[0])
    ap.parse_args(argv)
    out = audit()
    print(write_result(RESULT_NAME, out))
    print(json.dumps({k: v.get("pass") for k, v in out["checks"].items()}, indent=1))
    print(f"code findings: {out['code']['findings']} {out['code']['by_rule']}")
    if not out["pass"]:
        raise SystemExit("security audit: a check failed")


if __name__ == "__main__":
    main()
