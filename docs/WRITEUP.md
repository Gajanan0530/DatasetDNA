# DatasetDNA: reconstructing the lineage of public tabular datasets from their contents

> **Draft by Claude Code from committed results, 2026-12-26. To be rewritten by the owner.** It is not the owner's own writing. Every number links its result file; `eval/trace_numbers.py` checks that each one matches. Who wrote which code: `AI_USAGE.md`.

## Abstract

Public dataset hubs hold many tables that are copies, subsets, cleaned versions or merges of each other, usually without recorded provenance. We present DatasetDNA, which infers for a pair of tables whether they are related, the type of relation, which table came first, and a calibrated confidence, using only privacy-preserving sketches of their contents. Trained on a synthetic benchmark built from real OpenML tables and evaluated once on a frozen test split, it reaches a related-pair F1 of 0.9948 against 0.9612 for a reimplementation of the SimClone clone detector, and predicts direction with accuracy 0.9278 on the pairs where it commits ([results/phase5_test.json](results/phase5_test.json)). On documented families of real tables the task is much harder, and we report that gap as it is.

## 1. Introduction

A table on a public hub may be a renamed copy of another, a subset of its rows or columns, a version with rescaled or rounded values, or a merge of two sources. Knowing these links matters for three reasons. Benchmarks leak when a test table is a copy of a training table. Licences and credit flow from the original to its derivatives. And researchers comparing results need to know whether two "different" datasets are one.

Hub metadata rarely records lineage. The PMLB maintainers keep a hand-written list of duplicate groups (PMLB issue 167), which shows both that the problem is real and that it is found by people, one case at a time.

Existing work detects clones or finds joinable tables, but does not say which table came first. DatasetDNA adds direction and calibrated confidence, builds family trees over a hub, and does so from sketches: it never stores or shows cell values.

**Contributions.**
- A pipeline from raw tables to family trees: canonicalization, salted sketches, an LSH candidate index, column alignment with transform detection, pair features, relation and direction models, calibration, and a graph builder.
- A direction model that is antisymmetric by construction: swapping the two tables flips its answer exactly, and it abstains when content cannot show a direction.
- A lineage benchmark with labelled pairs, split by base dataset, with a frozen test split scored once.
- A full reproduction: a fresh clone rebuilds every result that can be rebuilt and matches the committed files.

## 2. Problem

Given tables A and B, predict:
- **related** or not;
- the **edge type**: parent of, sibling (two children of one parent) or unrelated;
- **labels** for a parent pair: exact copy, row subset, column subset, noise, numeric transform, merge, target change and others;
- the **direction**: A is the parent, B is the parent, or undetermined;
- a **calibrated chance** for each.

Over a hub, the pairwise answers become a graph whose connected parts are families and whose directed edges form trees.

A *false friend* is a pair of unrelated tables with the same column names and value domains. False friends are the hard negatives: value overlap alone cannot reject them.

## 3. Method

**Canonicalization.** Types and values are normalized, so the same data stored as integers or floats, with different null markers or column order, looks the same.

**Sketches.** Each table becomes a fingerprint: per column, salted MinHash sketches of exact and rounded values, quantiles, null rates and value patterns; per table, a sketch of sampled rows and shape statistics. Only fingerprints are stored. Raw files are deleted right after fingerprinting, and evidence shown to users uses column names and aggregate statistics only.

**Candidates.** Column sketches go into an LSH index, so a query is compared with a few candidates instead of the whole hub.

**Alignment and features.** For a candidate pair, columns are matched and transforms between them detected (scaling, shifting, rounding). Pair features cover value overlap, estimated row overlap, names, shapes and alignment: 51 features in all ([results/phase4_validation.json](results/phase4_validation.json)).

**Models.** Gradient-boosted classifiers predict relatedness, edge type and labels. The direction model is trained on each pair in both orders with opposite targets and predicts `p = 0.5 + (q(f) − q(swap(f))) / 2`, so swapping the tables turns `p` into `1 − p` and identical tables score exactly one half. All chances are calibrated with cross-fitting, so the reported calibration is measured on chances the calibrator did not see. The direction threshold is the most confident one whose abstain rate stays within the aim.

**Graph.** Links become families; within a family, edges are directed by the model, with upload dates breaking ties when the model abstains.

## 4. Benchmark

Base tables are real OpenML tables, pinned by sha256. From each base, a generator applies seeded mutations (row and column subsets, noise, transforms, merges, chains of steps) and builds false friends as hard negatives. Benchmark v2 holds 2445 pairs: 1710 train, 375 validation and 360 test ([results/benchmark_v2_stats.json](results/benchmark_v2_stats.json)).

Splits are by family, never by pair: 109 families in train, 20 in validation and 20 in test, so no base table's family appears in two splits ([results/benchmark_v2_stats.json](results/benchmark_v2_stats.json)). The test split was frozen by hash before any model was trained and scored exactly once (D-049).

A second benchmark built the same way from UCI tables tests transfer across hubs, and 25 documented families of real tables (from PMLB's duplicate list, OpenML and UCI) test real lineage ([results/phase6_real_families.json](results/phase6_real_families.json)).

## 5. Results

### 5.1 Cross-validation against aims set in advance

Before training, six aims were fixed (D-038). Grouped 5-fold cross-validation by base dataset on 2085 train and validation pairs meets all six ([results/phase4_validation.json](results/phase4_validation.json)):

| Aim | Target | Result | Source |
|---|---|---|---|
| Related F1 | at least 0.85 | 0.9922 | [phase4_validation](results/phase4_validation.json) |
| Related AUC | at least 0.9 | 0.997 | [phase4_validation](results/phase4_validation.json) |
| Related calibration error (ECE) | at most 0.05 | 0.0061 | [phase4_validation](results/phase4_validation.json) |
| Direction accuracy on decided pairs | at least 0.8 | 0.886 | [phase4_validation](results/phase4_validation.json) |
| Direction abstain rate | at most 0.2 | 0.1986 | [phase4_validation](results/phase4_validation.json) |
| False friends called related | at most 0.2 | 0.1223 | [phase4_validation](results/phase4_validation.json) |

Ablations show where direction comes from: without the shape features, direction accuracy on decided pairs drops to 0.7973, while removing names, rows, values or alignment changes it little ([results/phase4_validation.json](results/phase4_validation.json)).

### 5.2 The frozen test run

The test split has 360 pairs, 288 of them related ([results/phase5_test.json](results/phase5_test.json)). Confidence intervals (`ci95` in the file) are grouped bootstrap intervals over base datasets.

| Method | Related F1 | Related AUC | False friends called related | Source |
|---|---|---|---|---|
| DatasetDNA | 0.9948 | 0.9974 | 0.0833 | [phase5_test](results/phase5_test.json) |
| SimClone (reimplemented) | 0.9612 | 0.9585 | 0.75 | [phase5_test](results/phase5_test.json) |
| Value overlap | 0.9628 | 0.928 | | [phase5_test](results/phase5_test.json) |
| Column-name match | 0.9568 | 0.7843 | | [phase5_test](results/phase5_test.json) |

The related F1 interval for DatasetDNA is 0.9896 to 0.9983 ([results/phase5_test.json](results/phase5_test.json)). The clearest difference from SimClone is on false friends, which SimClone mostly calls related.

Direction: on 240 parent pairs, DatasetDNA decides 194 and is right on 0.9278 of them, abstaining on 0.1917; the "bigger table is the parent" rule reaches 0.7716 ([results/phase5_test.json](results/phase5_test.json)). Edge-type accuracy is 0.8944, and the labels' macro F1 is 0.6886: siblings are often called parent pairs ([results/phase5_test.json](results/phase5_test.json)).

### 5.3 Real families and other hubs

On the 7 real families whose tables the model never saw (87 pairs), 0.7011 of related pairs are retrieved as candidates and 0.5632 are found as links ([results/phase6_real_families.json](results/phase6_real_families.json)). This is far below the synthetic benchmark: real derivations include steps the generator does not make, such as target changes and re-encodings.

A model trained the same way on UCI base tables reaches related F1 0.9892 and direction accuracy 0.8487 on its own frozen UCI test split ([results/phase6_cross_hub.json](results/phase6_cross_hub.json)).

### 5.4 Family trees, a crawl and scale

On the documented parent-to-child steps of the real families, the tree with upload dates as a tiebreak draws 8 as direct arrows and 4 as longer paths, reverses none, and leaves 7 unlinked ([results/phase7_graph_real_families.json](results/phase7_graph_real_families.json)).

A crawl of 96 OpenML tables scored 214 candidate pairs and linked 5 as parent and child and 6 as siblings ([results/phase8_crawl_related_pairs.json](results/phase8_crawl_related_pairs.json)).

At 10005 tables, the candidate index avoids 0.999 of all pairwise comparisons ([results/phase3_scale_test.json](results/phase3_scale_test.json)).

## 6. Related work

**Clone detection.** SimClone (Yang et al., arXiv 2407.12802) detects tabular data clones from value-similarity features with supervised classifiers, trained on synthetic clones injected into UCI datasets. It answers clone or not clone, with no direction. We reimplemented it from the paper as our published baseline.

**Data discovery.** TabSketchFM (Khatiwada et al., arXiv 2407.01619) and the LakeBench benchmarks find unionable, joinable and subset tables in data lakes. This is discovery, not lineage with direction. We did not use it as a baseline because its code licence could not be verified.

**Hand-curated duplicates.** PMLB issue 167 lists duplicate groups by hand; we use them to seed the real families.

## 7. Limits

- **Synthetic training data.** Real families are much harder (Section 5.3).
- **False friends.** Narrow tables with shared names and value domains can still be called related; the golden false friend C is.
- **Generated tables.** Tables sampled from a model fitted to another table (OpenML's BNG tables) are called its parent instead of its child.
- **Labels.** Sibling and parent pairs are often confused, and some labels are weak.
- **Coverage.** The crawl covers OpenML only so far.
- **Licences.** The release package includes tables whose OpenML licence field says only "Public", an upload visibility rather than a licence grant (D-082).

All failures and weak results are logged in `docs/NEGATIVE_RESULTS.md`.

## 8. Reproducibility and privacy

A fresh clone with empty caches rebuilds every result that can be rebuilt and matches the committed files: 33 identical, the rest identical apart from documented and checked differences, and 7 not reproducible by design because they record a live crawl ([results/phase11_reproduce.json](results/phase11_reproduce.json)). The privacy and security audit passes all its checks ([results/phase11_security_audit.json](results/phase11_security_audit.json)).

The benchmark manifests and sketches are released as a package without cell values (`docs/DECISIONS.md`, D-081 and D-082).

## Authorship

The owner wrote the core modules by hand (canonicalization, sketches, the LSH index, alignment, features, the models, metrics, the graph and the crawl checkpoint). Claude Code wrote the tooling, tests, evaluation harness, baselines, API, UI and docs, including this draft. See `AI_USAGE.md` and `docs/CLAIMS.md`.
