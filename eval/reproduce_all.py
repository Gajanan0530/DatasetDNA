"""`make reproduce`: rebuild every result from a fresh clone, then compare with git (Phase 11).

Run it in a fresh clone (it refuses a dirty work tree). Every stage writes into the
clone's own `results/`, `docs/` and `benchmark/` files, exactly as the phase did. At the
end each tracked file is compared with the committed copy (`git show HEAD:<path>`):

* JSON results: the `result` part, with the `provenance` stamp and timing fields
  (seconds, minutes, elapsed) left out, and the left-out paths listed;
* every other file (figures, Markdown sheets, manifests, registries): byte for byte.

Stages, in phase order (D-076):

1. ``plan``: metadata only. Measures the bytes to download where the hub says (Phase 1
   bases from the registry, real-family members by HTTP HEAD); UCI sends no sizes, so
   they are listed as unknown. Every download in every stage then adds its real bytes to
   one ledger, and a download that would pass the budget (2.2 GB, D-076) stops
   mid-stream (`benchmark.openml_source.HttpClient.download`).
2. ``fetch_bases``, ``fetch_uci``: the files the committed registries list, each checked
   against its pinned sha256. The registries themselves are not rebuilt: they are live
   hub listings, and rebuilding them would drop the pins.
3. ``benchmarks`` and ``spot_checks`` (Phase 1), then Phases 2 to 7.

Three known differences are checked, not hidden:

* Bundles stamp the commit that trained them, so a rebuild has other bytes. Putting the
  committed stamp back must give the committed sha256 (``identical_apart_from_code_sha``).
  The Phase 4 bundle is then restamped in place, so the frozen test re-check runs on it.
* The committed Phase 3 recall, detection and diagnostics lack one base that had not
  finished sketching. They rerun on a corpus copy without it
  (``identical_on_committed_inputs``); the full-rebuild differences are listed too.
* Two Phase 1 results were written just before ff1baa9 changed how skips are reported:
  it added `incomplete_parquet` and lengthened the skip reasons. Only that field, and
  reasons whose committed text starts the rebuilt one, are excused
  (``identical_apart_from_later_reporting``, `LATER_REPORTING`).

Not reproduced, by design: the registry summaries (live listings) and every Phase 8
result (a crawl of what OpenML served that day; its data is never committed). The frozen
test split is not scored again: `phase5_test_run --rerun-identical` re-checks it, and the
file counts as ``identical_by_rerun_check`` only if the run's log shows that step passed.

Each finished step leaves a stamp in `data/cache/reproduce/`, so a stopped run resumes.

    uv run python -m eval.reproduce_all              # everything
    uv run python -m eval.reproduce_all --plan-only  # measure the downloads, change nothing
"""

from __future__ import annotations

import argparse
import functools
import json
import os
import re
import shutil
import subprocess
import sys
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from benchmark.openml_source import ledger_total
from datasetdna.config import REPO_ROOT, load_settings

BUDGET_GB = 2.2  # D-076: a hard stop on real bytes downloaded, all processes together
RESULT_NAME = "phase11_reproduce"
STAMPS = "reproduce"  # under data/cache

LISTING = "live hub listing; the registry is an input pinned by sha256"
NOT_REPRODUCED: dict[str, str] = {
    "results/phase1_registry_summary.json": LISTING,
    "results/phase6_uci_registry.json": LISTING,
    "results/phase8_crawl_openml.json": "live crawl snapshot (D-076)",
    "results/phase8_index_openml.json": "live crawl snapshot (D-076)",
    "results/phase8_crawl_related_pairs.json": "live crawl snapshot (D-076)",
    "results/phase8_privacy_audit.json": "live crawl snapshot (D-076)",
    "results/phase8_privacy_recheck.json": "live crawl snapshot (D-076)",
}
# Written by this run or later phases, not by a rebuilt stage.
SELF = {f"results/{RESULT_NAME}.json"}
LATER_PHASES = re.compile(r"^results/phase1[1-9]_")

# Manifests are frozen in git: the rebuild writes them here and compares (D-076).
BENCHMARKS = ("v1", "v2", "v3-uci")
REGISTRY_OF = {"v3-uci": "benchmark/uci_tables.yaml"}  # the others use base_tables.yaml
# Benchmarks whose generator later changed on purpose: rebuilt with the code that froze
# them, at the git_sha their manifest records, in a throwaway worktree (D-076).
OWN_CODE = {"v1": "superseded by v2 (D-022): the generator now makes quantile-v2 false friends"}
SCRATCH_MANIFESTS = REPO_ROOT / "data" / "cache" / STAMPS / "manifests"
MANIFEST_SKIP = {"git_sha"}  # the commit that built it, not part of the split

VOLATILE = re.compile(r"(^|_)(seconds|minutes|elapsed|wall)(_|$)")

# The committed Phase 3 results were computed before one base finished sketching
# (NEGATIVE_RESULTS, Phase 3): the files say so in `pairs_skipped_no_sketch`. The full
# rebuild includes it, so its numbers differ a little. To check the committed numbers on
# their own inputs, the three experiments rerun on a copy of the corpus without that base.
PHASE3_LEFT_OUT = "openml:42705"
PHASE3_AS_COMMITTED: dict[str, Step] = {
    "results/phase3_candidate_recall.json": ("eval.candidate_recall",),
    "results/phase3_transform_detection.json": ("eval.transform_detection",),
    "results/phase3_diagnostics.json": ("eval.phase3_diagnostics",),
}

# Bundles stamp the commit that trained them (`code_sha`), so a rebuild at a newer commit
# has other bytes even when every model weight is the same. Each is checked by putting the
# old commit back in the stamp: the bytes must then hash to the committed sha256.
# (name, committed result, path to its sha256 inside `result`, the commit to try first)
BUNDLE_CHECKS: tuple[tuple[str, str, tuple[str, ...]], ...] = (
    ("phase4", "results/phase4_validation.json", ("bundle", "sha256")),
    ("uci", "results/phase6_cross_hub.json", ("uci_model", "bundle_sha256")),
)
SHA_RE = re.compile(rb"[0-9a-f]{40}")

Step = tuple[str, ...]


@dataclass
class Stage:
    name: str
    steps: list[Step] = field(default_factory=list)
    call: Callable[[], dict[str, Any]] | None = None  # an in-process stage


# --------------------------------------------------------------------------- downloads


def _client() -> Any:
    from benchmark.openml_source import HttpClient

    return HttpClient(min_interval=1.0)


def non_base_members() -> list[Any]:
    from benchmark.base_tables import load_registry
    from eval import phase6_sketch as s6

    bases = {t.id for t in load_registry().tables}
    return [i for i in s6.load_tables().values() if i.id not in bases and i.status == "ok"]


def plan() -> dict[str, Any]:
    """Bytes to download, from the registry and HTTP HEAD. Downloads nothing."""
    from benchmark.base_tables import load_registry
    from benchmark.build_uci_registry import UCI_REGISTRY_PATH
    from datasetdna.collectors import uci
    from eval import phase6_sketch as s6

    client = _client()
    bases = load_registry().tables
    base_bytes = sum(t.parquet_bytes or 0 for t in bases)
    uci_tables = load_registry(UCI_REGISTRY_PATH).tables
    uci_bytes, unknown = 0, []
    for t in uci_tables:
        size = client.head_size(t.parquet_url) if t.parquet_url else None
        if size is None:
            unknown.append(t.id)
        uci_bytes += size or 0
    member_bytes = 0
    for info in non_base_members():
        try:
            if info.hub == "openml":
                _, url = s6.openml_member(client, info.id, info.family or "")
            else:
                url = uci.describe(client, int(info.id.split(":")[1])).data_url or ""
            size = client.head_size(url) if url else None
        except Exception:  # reported as unknown, never hidden
            size = None
        if size is None:
            unknown.append(info.id)
        member_bytes += size or 0
    total = base_bytes + uci_bytes + member_bytes
    return {
        "base_tables": {"n": len(bases), "bytes": base_bytes},
        "uci_tables": {"n": len(uci_tables), "bytes": uci_bytes},
        "family_members": {"n": len(non_base_members()), "bytes": member_bytes},
        "total_bytes": total,
        "unknown_size": sorted(unknown),
    }


def fetch_uci() -> dict[str, Any]:
    """Download the UCI tables the committed registry lists; check each pinned sha256."""
    from benchmark.base_tables import load_registry
    from benchmark.build_uci_registry import UCI_REGISTRY_PATH, fetch_one
    from datasetdna.collectors import uci

    settings = load_settings()
    client = _client()
    mismatched, downloaded = [], 0
    for t in load_registry(UCI_REGISTRY_PATH).tables:
        meta = uci.describe(client, t.hub_id)
        table, nbytes = fetch_one(client, meta, t.licence, settings)
        downloaded += nbytes
        if t.sha256 and table.sha256 != t.sha256:
            mismatched.append(t.id)
    if mismatched:
        raise SystemExit(f"UCI files differ from their pinned sha256: {', '.join(mismatched)}")
    return {"downloaded_bytes": downloaded}


def build_with_own_code(version: str) -> dict[str, Any]:
    """Build ``version`` with the code at the commit its committed manifest records."""
    sha = json.loads(committed(f"benchmark/manifests/{version}/manifest.json"))["git_sha"]
    tree = stamp_dir() / f"worktree_{version}"
    if tree.exists():
        git("worktree", "remove", "--force", str(tree))
    git("worktree", "add", "--detach", str(tree), sha)
    try:
        # Its frozen copy, if that commit has one (v1 was committed after it was built).
        shutil.rmtree(tree / "benchmark" / "manifests" / version, ignore_errors=True)
        env = {
            **os.environ,
            "DATASETDNA_DATA_CACHE_DIR": str(load_settings().data_cache_dir),
            "DATASETDNA_RESULTS_DIR": str(load_settings().results_dir),
        }
        subprocess.run(
            [sys.executable, "-m", "benchmark.build_benchmark", "--version", version],
            check=True,
            cwd=tree,
            env=env,
        )
        dest = SCRATCH_MANIFESTS / version
        shutil.rmtree(dest, ignore_errors=True)
        shutil.copytree(tree / "benchmark" / "manifests" / version, dest)
    finally:
        git("worktree", "remove", "--force", str(tree))
    return {"built_at": sha, "why": OWN_CODE[version]}


def phase3_keys_only_in(base: str, groups: Sequence[Sequence[Any]], hidden: str) -> set[str]:
    """Store keys that only the group of ``base`` sketches (a key may be in two groups)."""

    def keys(group: Sequence[Any]) -> set[str]:
        out: set[str] = set()
        for p in group:
            out |= {p.a.key(), p.b.key()}
            if p.edge == "PARENT_OF":
                out.add(p.b.key() + hidden)
        return out

    mine = [keys(g) for g in groups if g[0].a.base_id == base]
    if not mine:
        raise SystemExit(f"no Phase 3 group for {base}")
    others = set().union(*(keys(g) for g in groups if g[0].a.base_id != base))
    return mine[0] - others


def as_committed_dir() -> Path:
    return stamp_dir() / "phase3_as_committed"


def phase3_as_committed() -> dict[str, Any]:
    """Rerun three Phase 3 experiments on a corpus copy without the base they lacked."""
    from datasetdna.index.store import SketchStore
    from eval import phase3_corpus as pc

    scratch = as_committed_dir()
    shutil.rmtree(scratch, ignore_errors=True)
    corpus = scratch / "cache" / "experiments" / pc.CORPUS_NAME
    shutil.copytree(pc.corpus_dir(), corpus)
    drop = phase3_keys_only_in(PHASE3_LEFT_OUT, pc.group_pairs(pc.load_pairs()), pc.HIDDEN_SUFFIX)
    with SketchStore(corpus / pc.store_path().name) as store:
        dropped = [k for k in sorted(drop) if k in store]
        for k in dropped:
            store.delete(k)
    (corpus / "truth" / pc.truth_file(PHASE3_LEFT_OUT).name).unlink(missing_ok=True)
    env = {
        **os.environ,
        "DATASETDNA_DATA_CACHE_DIR": str(scratch / "cache"),
        "DATASETDNA_RESULTS_DIR": str(scratch / "results"),
    }
    for step in PHASE3_AS_COMMITTED.values():
        subprocess.run([sys.executable, "-m", *step], check=True, cwd=REPO_ROOT, env=env)
    shutil.rmtree(scratch / "cache")  # 300 MB; the results stay for the comparison
    return {"left_out_base": PHASE3_LEFT_OUT, "tables_left_out": len(dropped)}


def restamped_sha(data: bytes, built_at: str, commits: Sequence[str], want: str) -> str | None:
    """The commit that, put in place of ``built_at`` in the stamp, gives sha256 ``want``."""
    import hashlib

    old = built_at.encode()
    if data.count(old) != 1:
        return None
    for c in commits:
        if hashlib.sha256(data.replace(old, c.encode())).hexdigest() == want:
            return c
    return None


def bundle_file(name: str) -> Path:
    from datasetdna.bundle import bundle_path
    from eval import phase6_cross_hub

    return bundle_path() if name == "phase4" else phase6_cross_hub.bundle_path()


def check_bundle_stamp(name: str) -> dict[str, Any]:
    """Prove a rebuilt bundle differs from the committed one only in its commit stamp.

    The Phase 4 bundle is then restamped in place, so the later stages that require the
    frozen bundle (D-048) run on exactly its bytes; the as-built file is kept beside it.
    """
    import hashlib

    _, result_path, keys = next(b for b in BUNDLE_CHECKS if b[0] == name)
    committed_result = json.loads(committed(result_path))
    want: Any = committed_result["result"]
    for k in keys:
        want = want[k]
    path = bundle_file(name)
    data = path.read_bytes()
    got = hashlib.sha256(data).hexdigest()
    if got == want:
        return {"bundle": name, "status": "identical", "sha256": got}
    built_at = json.loads(path.with_name(path.name + ".json").read_text("utf-8"))["code_sha"]
    hint = str(committed_result["provenance"].get("git_sha") or "")
    commits = [hint, *git("rev-list", "HEAD").split()]
    stamped = restamped_sha(data, built_at, [c for c in commits if c], str(want))
    if stamped is None:
        raise SystemExit(f"the rebuilt {name} bundle differs from the committed one")
    if name == "phase4":
        path.with_name(path.stem + ".as_built.pkl").write_bytes(data)
        path.write_bytes(data.replace(built_at.encode(), stamped.encode()))
    return {
        "bundle": name,
        "status": "identical_apart_from_code_sha",
        "built_at": built_at,
        "committed_stamp": stamped,
        "rebuilt_sha256": got,
        "committed_sha256": want,
    }


# --------------------------------------------------------------------------- stages


def stages() -> list[Stage]:
    return [
        Stage("fetch_bases", [("benchmark.fetch_base_tables", "--allow-over-budget")]),
        Stage("fetch_uci", call=fetch_uci),
        Stage(
            "benchmarks",
            [
                (
                    "benchmark.build_benchmark",
                    "--version",
                    v,
                    "--manifest-root",
                    str(SCRATCH_MANIFESTS),
                    *(("--registry", REGISTRY_OF[v]) if v in REGISTRY_OF else ()),
                )
                for v in BENCHMARKS
                if v not in OWN_CODE
            ],
        ),
        *[
            Stage(f"benchmark_{v}_own_code", call=functools.partial(build_with_own_code, v))
            for v in OWN_CODE
        ],
        Stage(
            "spot_checks",
            [
                ("benchmark.spot_check", "--version", "v1"),
                ("benchmark.spot_check", "--version", "v2"),
            ],
        ),
        Stage("phase2", [("eval.fingerprint_experiment",)]),
        Stage(
            "phase3",
            [
                ("eval.phase3_corpus",),
                ("eval.candidate_recall",),
                ("eval.transform_detection",),
                ("eval.phase3_diagnostics",),
                ("eval.scale_test",),
            ],
        ),
        Stage("phase3_as_committed", call=phase3_as_committed),
        Stage(
            "phase4",
            [
                ("eval.phase4_features",),
                ("eval.phase4_validation", "--no-wandb"),
                ("eval.phase4_golden",),
            ],
        ),
        Stage("bundle_phase4", call=functools.partial(check_bundle_stamp, "phase4")),
        Stage(
            "phase5",
            [
                ("eval.phase5_simclone",),
                ("eval.phase5_test_corpus",),
                ("eval.phase5_test_run", "--rerun-identical"),
                ("eval.phase5_errors",),
                ("eval.phase5_figures",),
            ],
        ),
        Stage(
            "phase6",
            [
                ("eval.phase6_sketch",),
                ("eval.phase6_real_families",),
                ("eval.phase6_hand_check",),
                ("eval.phase6_cross_hub", "corpus"),
                ("eval.phase6_cross_hub", "features"),
                ("eval.phase6_cross_hub", "train"),
                ("eval.phase6_cross_hub", "score"),
            ],
        ),
        Stage("bundle_uci", call=functools.partial(check_bundle_stamp, "uci")),
        Stage("phase7", [("eval.phase7_graph_real_families",)]),
    ]


def stamp_dir() -> Path:
    d = load_settings().data_cache_dir / STAMPS
    d.mkdir(parents=True, exist_ok=True)
    return d


def run_stage(stage: Stage, log: list[dict[str, Any]]) -> None:
    items: list[tuple[str, Step | None]] = (
        [(stage.name, None)]
        if stage.call
        else [(f"{stage.name}.{i}", s) for i, s in enumerate(stage.steps)]
    )
    for key, step in items:
        done = stamp_dir() / f"{key}.done"
        if done.exists():
            log.append(json.loads(done.read_text(encoding="utf-8")))
            print(f"==> {key}: done earlier", flush=True)
            continue
        print(f"==> {key}: {' '.join(step) if step else stage.name}", flush=True)
        t0 = time.monotonic()
        extra: dict[str, Any] = {}
        if step is None:
            assert stage.call is not None
            extra = stage.call()
        else:
            subprocess.run(
                [sys.executable, "-m", *step], check=True, cwd=REPO_ROOT, env=os.environ.copy()
            )
        entry = {
            "step": key,
            "command": " ".join(step) if step else stage.name,
            "seconds": round(time.monotonic() - t0, 1),
            **extra,
        }
        done.write_text(json.dumps(entry), encoding="utf-8")
        log.append(entry)


# --------------------------------------------------------------------------- compare


def git(*args: str) -> str:
    return subprocess.run(
        ["git", *args], check=True, cwd=REPO_ROOT, capture_output=True, text=True
    ).stdout


def committed(path: str) -> bytes:
    return subprocess.run(
        ["git", "show", f"HEAD:{path}"], check=True, cwd=REPO_ROOT, capture_output=True
    ).stdout


def strip_volatile(x: Any, path: str = "", dropped: list[str] | None = None) -> Any:
    """``x`` without timing fields; their paths go to ``dropped``."""
    if isinstance(x, dict):
        out = {}
        for k, v in x.items():
            p = f"{path}.{k}" if path else str(k)
            if VOLATILE.search(str(k)):
                if dropped is not None:
                    dropped.append(p)
                continue
            out[k] = strip_volatile(v, p, dropped)
        return out
    if isinstance(x, list):
        return [strip_volatile(v, f"{path}[]", dropped) for v in x]
    return x


def diff_paths(a: Any, b: Any, path: str = "") -> list[str]:
    """Where two JSON values differ (first 20)."""
    if type(a) is not type(b):
        return [path or "."]
    if isinstance(a, dict):
        out: list[str] = []
        for k in sorted(set(a) | set(b), key=str):
            p = f"{path}.{k}" if path else str(k)
            out += [p] if k not in a or k not in b else diff_paths(a[k], b[k], p)
        return out[:20]
    if isinstance(a, list):
        if len(a) != len(b):
            return [f"{path} (length {len(b)} vs {len(a)})"]
        out = []
        for i, (x, y) in enumerate(zip(a, b, strict=True)):
            out += diff_paths(x, y, f"{path}[{i}]")
        return out[:20]
    return [] if a == b else [path or "."]


def no_stamp(data: bytes) -> bytes:
    """A Markdown result without its first-line provenance comment."""
    return b"\n".join(x for x in data.split(b"\n") if not x.startswith(b"<!-- provenance:"))


# Lines edited by hand after a script wrote the file, before it was committed. Reported,
# never hidden: the file is "identical apart from known edits" (NEGATIVE_RESULTS, Phase 11).
KNOWN_EDITS: dict[str, list[tuple[bytes, bytes]]] = {
    "results/phase1_spot_check_v2.md": [
        (
            b"# Phase 1 spot check: 30 benchmark pairs\n",
            b"# Phase 1 spot check: 30 benchmark pairs (v2)\n",
        )
    ],
}


# Results written just before a commit changed how they report, not what they find
# (NEGATIVE_RESULTS, Phase 11). Excused only as listed: a field the commit added, or a
# reason under ``longer`` whose committed text is the exact start of the rebuilt one.
LATER_REPORTING: dict[str, dict[str, Any]] = {
    "results/phase1_fetch_all.json": {"commit": "ff1baa9", "added": ["incomplete_parquet"]},
    "results/benchmark_v2_stats.json": {"commit": "ff1baa9", "longer": "skipped_bases."},
}
# Results that are checked by a rerun, never rewritten (D-049): the step that checks.
RERUN_CHECKED = {"results/phase5_test.json": "eval.phase5_test_run --rerun-identical"}
MISSING = object()


def is_placeholder(path: str) -> bool:
    """A file such as ``results/.gitkeep``: it keeps the folder in git, not a result."""
    return Path(path).name.startswith(".")


def rerun_checked(path: str, ran: set[str]) -> dict[str, Any]:
    step = RERUN_CHECKED[path]
    return {"status": "identical_by_rerun_check" if step in ran else "not_written", "by": step}


def later_reporting(path: str, old: Any, new: Any, where: list[str]) -> bool:
    rule = LATER_REPORTING.get(path)
    if not rule or not where:
        return False
    for w in where:
        o, n = get(old, w), get(new, w)
        added = w in rule.get("added", []) and o is MISSING
        prefix = rule.get("longer")
        longer = (
            prefix is not None
            and w.startswith(prefix)
            and isinstance(o, str)
            and isinstance(n, str)
            and n.startswith(o)
        )
        if not (added or longer):
            return False
    return True


def compare_markdown(path: str, rebuilt: bytes) -> dict[str, Any]:
    new, old = no_stamp(rebuilt), no_stamp(committed(path))
    if new == old:
        return {"status": "identical"}
    edits = KNOWN_EDITS.get(path, [])
    for script_line, committed_line in edits:
        new = new.replace(script_line, committed_line, 1)
    if edits and new == old:
        return {
            "status": "identical_apart_from_known_edits",
            "edits": [c.decode().strip() for _, c in edits],
        }
    return {"status": "differs"}


def at(x: Any, path: str) -> Any:
    """The value at a `diff_paths` path such as ``a.b[2].c``."""
    for part in re.findall(r"[^.\[\]]+|\[\d+\]", path):
        x = x[int(part[1:-1])] if part.startswith("[") else x[part]
    return x


def get(x: Any, path: str) -> Any:
    """``at``, or ``MISSING`` where one side lacks the path."""
    try:
        return at(x, path)
    except (KeyError, IndexError, TypeError):
        return MISSING


def compare_json(
    path: str, new_file: Path | None = None, restamped: dict[str, str] | None = None
) -> dict[str, Any]:
    """Compare one JSON result. ``restamped`` maps a rebuilt bundle sha256 to the committed
    one, for bundles proved identical apart from their commit stamp (`check_bundle_stamp`)."""
    old = json.loads(committed(path))["result"]
    new = json.loads((new_file or REPO_ROOT / path).read_text(encoding="utf-8"))["result"]
    dropped: list[str] = []
    o, n = strip_volatile(old, dropped=dropped), strip_volatile(new)
    where = diff_paths(o, n)
    status = "identical" if not where else "differs"
    stamps = restamped or {}
    if where and all(
        isinstance(get(n, w), str) and stamps.get(get(n, w)) == get(o, w) for w in where
    ):
        status = "identical_apart_from_code_sha"
    out: dict[str, Any] = {
        "status": status,
        "differs_at": where,
        "timing_fields_left_out": len(set(dropped)),
    }
    if status == "differs" and later_reporting(path, o, n, where):
        out["status"] = "identical_apart_from_later_reporting"
        out["reporting_changed_in"] = LATER_REPORTING[path]["commit"]
    return out


def compare_phase3_as_committed(path: str) -> dict[str, Any]:
    """The committed file against the rerun on its own inputs; the full rebuild reported."""
    rerun = as_committed_dir() / "results" / Path(path).name
    if not rerun.exists():
        return {"status": "missing", "differs_at": [str(rerun)]}
    out = compare_json(path, rerun)
    full = compare_json(path)
    if out["status"] == "identical":
        out["status"] = "identical_on_committed_inputs"
    out["full_rebuild"] = {
        "left_out_base_included": PHASE3_LEFT_OUT,
        "status": full["status"],
        "differs_at": full["differs_at"],
    }
    return out


def compare_manifests(scratch: Path = SCRATCH_MANIFESTS) -> dict[str, Any]:
    """Each committed manifest file against the one the rebuild wrote into scratch."""
    out: dict[str, Any] = {}
    for p in git("ls-files", "benchmark/manifests").splitlines():
        rel = Path(p).relative_to("benchmark/manifests")
        new = scratch / rel
        if not new.exists():
            out[p] = {"status": "missing"}
        elif rel.name == "manifest.json":
            old_m = {k: v for k, v in json.loads(committed(p)).items() if k not in MANIFEST_SKIP}
            new_m = {
                k: v for k, v in json.loads(new.read_bytes()).items() if k not in MANIFEST_SKIP
            }
            where = diff_paths(old_m, new_m)
            out[p] = {"status": "identical" if not where else "differs", "differs_at": where}
        else:
            same = new.read_bytes() == committed(p)
            out[p] = {"status": "identical" if same else "differs"}
    return out


def compare(
    written_since: float,
    restamped: dict[str, str] | None = None,
    ran: set[str] | None = None,
) -> dict[str, Any]:
    """``ran`` holds the commands this run's log shows as passed."""
    tracked = [p for p in git("ls-files").splitlines()]
    files: dict[str, Any] = {}
    for p in sorted(tracked):
        full = REPO_ROOT / p
        if p in SELF or LATER_PHASES.match(p) or is_placeholder(p):
            continue
        if p in RERUN_CHECKED:
            files[p] = rerun_checked(p, ran or set())
            continue
        if p in NOT_REPRODUCED:
            files[p] = {"status": "not_reproduced", "reason": NOT_REPRODUCED[p]}
            continue
        if not full.exists():
            files[p] = {"status": "missing"}
            continue
        rebuilt = full.stat().st_mtime >= written_since
        if p in PHASE3_AS_COMMITTED:
            files[p] = compare_phase3_as_committed(p)
        elif p.startswith("results/") and p.endswith(".json"):
            files[p] = (
                compare_json(p, restamped=restamped) if rebuilt else {"status": "not_written"}
            )
        elif p.startswith("results/") and p.endswith(".md"):
            files[p] = (
                compare_markdown(p, full.read_bytes()) if rebuilt else {"status": "not_written"}
            )
        elif full.read_bytes() != committed(p):
            files[p] = {"status": "differs", "differs_at": ["bytes"]}
        elif p.startswith("results/"):
            files[p] = {"status": "identical" if rebuilt else "not_written"}
    files.update(compare_manifests())
    untracked = [
        u
        for u in git("ls-files", "--others", "--exclude-standard").splitlines()
        if not u.startswith("results/phase11")
    ]
    counts: dict[str, int] = {}
    for v in files.values():
        counts[v["status"]] = counts.get(v["status"], 0) + 1
    bad = {k: v for k, v in files.items() if v["status"] in ("differs", "missing", "not_written")}
    return {"counts": counts, "problems": bad, "files": files, "new_untracked_files": untracked}


# --------------------------------------------------------------------------- main


def logged_steps(stamps: Path) -> list[dict[str, Any]]:
    """The finished steps, read back from their stamps (for ``--compare-only``)."""
    return [json.loads(f.read_text(encoding="utf-8")) for f in sorted(stamps.glob("*.done"))]


def portable(command: str, root: Path = REPO_ROOT) -> str:
    """A logged command with paths relative to the clone, so no machine path is committed."""
    return command.replace(f"{root}{os.sep}", "").replace(str(root), ".")


def main(argv: Sequence[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=(__doc__ or "").split("\n")[0])
    ap.add_argument("--plan-only", action="store_true", help="measure the downloads and stop")
    ap.add_argument("--max-gb", type=float, default=BUDGET_GB)
    ap.add_argument("--compare-only", action="store_true", help="skip the stages")
    ap.add_argument("--allow-dirty", action="store_true", help="for tests only")
    args = ap.parse_args(argv)
    log: list[dict[str, Any]] = []
    first = stamp_dir() / "started"
    # Only a new run needs a clean tree: a resumed one has already rewritten results.
    dirty = git("status", "--porcelain", "--untracked-files=no").strip()
    if not first.exists() and dirty and not (args.allow_dirty or args.compare_only):
        raise SystemExit("the work tree has changes: run this in a fresh clone")
    if not first.exists():
        first.write_text(str(time.time()), encoding="utf-8")
    started = float(first.read_text(encoding="utf-8"))
    ledger = stamp_dir() / "downloaded_bytes.log"
    os.environ["DATASETDNA_DOWNLOAD_LEDGER"] = str(ledger)
    os.environ["DATASETDNA_DOWNLOAD_BUDGET"] = str(int(args.max_gb * 1e9))
    if not args.compare_only:
        p = plan()
        print(json.dumps(p, indent=2), flush=True)
        if p["total_bytes"] > args.max_gb * 1e9:
            raise SystemExit(
                f"planned {p['total_bytes']} bytes, over the {args.max_gb} GB budget: ask the owner"
            )
        if args.plan_only:
            return
        log.append({"step": "plan", **p})
        for st in stages():
            run_stage(st, log)
    else:
        log = logged_steps(stamp_dir())
    for e in log:
        if "command" in e:
            e["command"] = portable(e["command"])
    report = {
        "head": git("rev-parse", "HEAD").strip(),
        "python": sys.version.split()[0],
        "platform": sys.platform,
        "download_budget_bytes": int(args.max_gb * 1e9),
        "downloaded_bytes": ledger_total(ledger),
        "steps": log,
        **compare(
            started,
            {
                e["rebuilt_sha256"]: e["committed_sha256"]
                for e in log
                if e.get("status") == "identical_apart_from_code_sha"
            },
            {e["command"] for e in log if "command" in e},
        ),
    }
    from datasetdna.results import write_result

    print(write_result(RESULT_NAME, report))
    print(json.dumps(report["counts"]))
    if report["problems"]:
        raise SystemExit("not reproduced: " + ", ".join(sorted(report["problems"])))
    print("reproduced: every result that can be rebuilt matches the committed one")


if __name__ == "__main__":
    main()
