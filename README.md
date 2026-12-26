# DatasetDNA

Reconstructs the lineage ("family tree") of public tabular datasets from their contents alone. For each pair of related tables it reports the **relationship type**, the **direction** (which table came first), a **calibrated confidence** and the **evidence** (column names and aggregate statistics, never cell values).

**Live demo:** [gajanan0530.github.io/DatasetDNA](https://gajanan0530.github.io/DatasetDNA/). It is read-only: you can search the OpenML tables from the project's crawl, open a table's family tree and evidence, and browse the map. Uploads and feedback need the app running on your machine (see the quick start).

**Status:** v1.0. All phases are done and approved. Every number below links the committed result file it comes from, and a test (`eval/trace_numbers.py`) fails if one does not match.

## The problem

Public hubs such as OpenML, UCI and PMLB hold many tables that are copies, subsets, cleaned versions or merges of each other, often under different names. PMLB's own issue tracker lists such duplicate groups (issue 167). Metadata rarely says which table came from which. This matters for benchmark leakage (a test table that is a copy of a training table), for licensing and for credit.

DatasetDNA answers: *given two tables, are they related, how, and which way?* Then it builds a family tree over a whole hub.

## What it outputs

For each linked pair:
- **Type:** parent of, sibling or unrelated, plus labels such as column subset, row subset, noise, numeric transform, merge or exact copy.
- **Direction:** A is the parent, B is the parent, or undetermined (it abstains when the content cannot show a direction).
- **Confidence:** calibrated chances: a link given a high chance is right about that often on held-out data.
- **Evidence:** the features that drove the call, the column mapping and the transforms found.

## Quick start

```bash
uv sync
make demo        # the API and the web UI on the golden example, at http://127.0.0.1:8000
make test        # the full test suite
make reproduce   # rebuild every result from a fresh clone and compare with git
```

Docker: `docker compose up` serves the same app on 127.0.0.1:8000 (`docs/SECURITY.md` explains what a public deployment still needs).

## How it works

Ten layers, from hub to UI (`docs/ARCHITECTURE.md`):

1. **Fetch** public tables, each pinned by sha256; raw files are deleted right after fingerprinting.
2. **Canonicalize** types and values, so the same data stored differently looks the same.
3. **Sketch** each table: salted MinHash and value sketches per column, row sketches, shape statistics. Only these are stored.
4. **Index** the sketches with LSH, so a query compares a table with a few candidates, not the whole hub.
5. **Align** columns between two tables and detect transforms (scaling, rounding, shifts).
6. **Features** for each candidate pair: value overlap, row overlap, names, shapes, alignment.
7. **Model:** gradient-boosted models for related or not, edge type and labels, and a direction model that is antisymmetric by construction; all calibrated.
8. **Graph:** links become families; upload dates break ties in direction.
9. **API:** Flask with Pydantic schemas and OpenAPI, plus an upload mode that sketches on the user's machine.
10. **UI:** React and Cytoscape: search, a family tree, an evidence panel, a global map.

## Results

Training and validation use a synthetic benchmark built from real OpenML base tables, split by base dataset (never by pair), so a family never sits in two splits. The test split was frozen and scored once (D-049).

### Frozen test run against baselines (Phase 5)

360 test pairs, 288 related, scored once with the frozen model ([results/phase5_test.json](results/phase5_test.json)).

| Method | Related F1 | Related AUC | False friends called related | Source |
|---|---|---|---|---|
| DatasetDNA | 0.9948 | 0.9974 | 0.0833 | [phase5_test](results/phase5_test.json) |
| SimClone (reimplemented) | 0.9612 | 0.9585 | 0.75 | [phase5_test](results/phase5_test.json) |
| Value overlap | 0.9628 | 0.928 | | [phase5_test](results/phase5_test.json) |
| Column-name match | 0.9568 | 0.7843 | | [phase5_test](results/phase5_test.json) |
| Always related | 0.8889 | | | [phase5_test](results/phase5_test.json) |

Direction on the 240 parent pairs: accuracy 0.9278 on the 194 it decided, abstaining on 0.1917; the "bigger table is the parent" rule gets 0.7716 and abstains on 0.325 ([results/phase5_test.json](results/phase5_test.json)). Related calibration error (ECE) is 0.0098 ([results/phase5_test.json](results/phase5_test.json)).

### Cross-validation against the planned aims (Phase 4)

Grouped 5-fold cross-validation by base dataset on 2085 train and validation pairs. All six aims set before training (D-038) are met ([results/phase4_validation.json](results/phase4_validation.json)).

| Aim | Target | Result | Source |
|---|---|---|---|
| Related F1 at least | 0.85 | 0.9922 | [phase4_validation](results/phase4_validation.json) |
| Related AUC at least | 0.9 | 0.997 | [phase4_validation](results/phase4_validation.json) |
| Related ECE at most | 0.05 | 0.0061 | [phase4_validation](results/phase4_validation.json) |
| Direction accuracy at least | 0.8 | 0.886 | [phase4_validation](results/phase4_validation.json) |
| Direction abstain rate at most | 0.2 | 0.1986 | [phase4_validation](results/phase4_validation.json) |
| False friends called related at most | 0.2 | 0.1223 | [phase4_validation](results/phase4_validation.json) |

### Real dataset families (Phase 6)

25 documented families of real OpenML, UCI and PMLB tables, 299 pairs ([results/phase6_real_families.json](results/phase6_real_families.json)). On the 7 families whose tables the model never saw (87 pairs), 0.7011 of related pairs are retrieved among the candidates and 0.5632 are found as links ([results/phase6_real_families.json](results/phase6_real_families.json)). Real families are much harder than the synthetic benchmark.

Cross-hub: a model trained the same way on UCI base tables scores related F1 0.9892 and direction accuracy 0.8487 on its own frozen UCI test split ([results/phase6_cross_hub.json](results/phase6_cross_hub.json)).

### Family trees (Phase 7)

Of the documented parent-to-child steps in the real families, the tree with upload dates as a tiebreak draws 8 as direct arrows and 4 as longer paths, reverses none, and leaves 7 unlinked ([results/phase7_graph_real_families.json](results/phase7_graph_real_families.json)).

### A real crawl (Phase 8)

96 OpenML tables indexed and 214 candidate pairs scored: 5 linked as parent and child, 6 as siblings ([results/phase8_crawl_related_pairs.json](results/phase8_crawl_related_pairs.json)).

### Candidates and scale (Phase 3)

Over 2241 indexed tables, the true parent is among the top 10 candidates for 0.7167 of queries ([results/phase3_candidate_recall.json](results/phase3_candidate_recall.json)). At 10005 tables, the index avoids 0.999 of all pairwise comparisons ([results/phase3_scale_test.json](results/phase3_scale_test.json)).

### Reproducibility and engineering (Phase 11)

- A fresh clone rebuilds every rebuildable result and matches git: 33 identical results, the rest identical apart from documented, checked differences (D-078), 7 not reproducible by design ([results/phase11_reproduce.json](results/phase11_reproduce.json)).
- Test coverage 80.57% without data caches, as on CI ([results/phase11_coverage.json](results/phase11_coverage.json)).
- On 96 indexed tables, a lookup by file takes 109.25 ms at p95 ([results/phase11_performance.json](results/phase11_performance.json)).
- The security and privacy audit passes all its checks ([results/phase11_security_audit.json](results/phase11_security_audit.json)).

## Benchmark release

The v1.0 package holds the frozen pair manifests, the base-table registries and 4690 table sketches: salted hashes, column names and aggregate statistics, no cell values ([results/phase12_release.json](results/phase12_release.json)). Tables with GPL, non-commercial or unknown licences appear by ID and sha256 only (D-081, D-082). Checksums: `release/MANIFEST.sha256`. Build it with `make release`.

## Related work

- **SimClone** (Yang et al., arXiv 2407.12802) detects tabular clones from value similarity with supervised classifiers. It gives a clone or not-clone answer with no direction. DatasetDNA reimplements it from the paper as its published baseline (D-051).
- **TabSketchFM and LakeBench** (Khatiwada et al., arXiv 2407.01619) find unionable, joinable and subset tables in data lakes: discovery, not lineage with direction. Left out as a baseline because its code licence could not be verified (D-051).
- **PMLB issue 167** lists duplicate dataset groups by hand; those groups seed the real-family list.
- Sources and what was verified: `docs/RESEARCH_NOTES.md`.

## Limits

All logged in `docs/NEGATIVE_RESULTS.md`:
- **False friends:** tables with the same column names and value domains can be called related (the golden false friend C is).
- **Generated tables point the wrong way:** a table sampled from a model of another (OpenML's BNG tables) is called its parent.
- **Real families are harder than the synthetic benchmark** (Phase 6 above), because the training data is synthetic.
- **Evidence wording** is plain but sometimes awkward; rewording is candidate work.
- **The crawl covers OpenML only** so far; UCI and PMLB are used in the families and cross-hub tests.

## Who wrote what

The project owner wrote the 19 owner modules by hand: canonicalization, fingerprints, LSH, alignment, features, models, metrics, graph and checkpointing. Claude Code wrote everything else: tooling, tests, the evaluation harness, the API, the UI and the docs. See `docs/OWNERSHIP.md`, `AI_USAGE.md` and the claims ledger `docs/CLAIMS.md`.

## License

The code is under the MIT License (`LICENSE`). It does not cover the datasets: each base table keeps its own licence, listed in the benchmark registries and in the release package's `LICENSES.md` (D-082, D-085).

## More

- Spec: `docs/SPEC.md` (full: `docs/MASTER_PROMPT.md`). Progress: `docs/PROGRESS.md`. Decisions: `docs/DECISIONS.md`.
- API: `docs/API.md`. UI: `docs/UI.md`. Crawling: `docs/CRAWL.md`. Security: `docs/SECURITY.md`. Model cards: `docs/model_cards/`.
