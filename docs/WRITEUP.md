# DatasetDNA: reconstructing the lineage of public tabular datasets from contents

26 Dec 2026 · @Gajanan

## Abstract

Public dataset hubs are full of tables that are really just copies, subsets, cleaned-up versions or merges of each other — and almost none of that history ever gets written down anywhere. DatasetDNA looks at a pair of tables and works out whether they’re related, what kind of relation it is, which one came first, and how confident it is about all of that — using nothing but privacy-preserving sketches of the data, never the raw values. Trained on a synthetic benchmark built from real OpenML tables and scored once on a frozen test split, it reaches a related-pair F1 of 0.9948, well ahead of a reimplementation of the SimClone clone detector at 0.9612, and gets the direction right 0.9278 of the time on the pairs it’s willing to commit to ([results/phase5_test.json](../results/phase5_test.json)). On real, documented families of tables the job is a lot harder, and that gap is reported honestly rather than smoothed over.

## 1. Introduction

A table sitting on a public hub might secretly be a renamed copy of another one, a subset of its rows or columns, a rescaled or rounded version, or a merge of two different sources. Knowing which of these is true matters for three real reasons. A benchmark quietly leaks when its “test” table turns out to be a copy of something a model already trained on. Licences and credit are supposed to flow from an original dataset to its derivatives, but they can’t if nobody knows the derivative exists. And anyone comparing results across papers needs to know whether two “different” datasets are secretly the same one.

Hub metadata almost never records any of this. The PMLB maintainers keep a hand-written list of duplicate groups (PMLB issue 167) — proof both that the problem is real and that, right now, the only way to catch it is a person going case by case.

Existing tools can detect clones or find tables that join together, but none of them say which table came first. DatasetDNA adds direction and a calibrated confidence score, and builds full family trees across a hub — all from sketches, so it never stores or shows a single cell value.

**Contributions.**

- A full pipeline from raw tables to family trees: canonicalization, salted sketches, an LSH candidate index, column alignment with transform detection, pair features, relation and direction models, calibration, and a graph builder.
- A direction model that’s antisymmetric by construction — swap the two tables and its answer flips exactly, and it abstains outright when the content just doesn’t show a direction.
- A lineage benchmark of labelled pairs, split by base dataset, with a frozen test split scored exactly once.
- A fully reproducible pipeline: a fresh clone rebuilds every result that can be rebuilt and matches what’s already committed.

## 2. Problem

Given two tables, A and B, the job is to predict:

- whether they’re related at all;
- the edge type — parent of, sibling (two children of the same parent), or unrelated;
- for a parent pair, the labels that describe the relation: exact copy, row subset, column subset, noise, numeric transform, merge, target change, and a few others;
- the direction — A is the parent, B is the parent, or undetermined;
- a calibrated confidence for each of these.

Run across a whole hub, these pairwise answers become a graph: its connected parts are families, and its directed edges form trees.

A *false friend* is a pair of genuinely unrelated tables that just happen to share column names and value domains. These are the hard negatives in this problem — value overlap alone can’t tell them apart from the real thing.

## 3. Method

**Canonicalization.** Types and values get normalized first, so the same underlying data — whether it’s stored as integers or floats, uses different null markers, or has its columns in a different order — ends up looking identical.

**Sketches.** Every table is turned into a fingerprint: per column, that’s salted MinHash sketches of exact and rounded values, quantiles, null rates and value patterns; per table, it’s a sketch of sampled rows plus shape statistics. Only the fingerprints are ever stored — raw files are deleted the moment fingerprinting finishes, and anything shown back to a user uses column names and aggregate statistics only, nothing more.

**Candidates.** Column sketches go into an LSH index, so a query only has to be compared against a handful of candidates instead of the entire hub.

**Alignment and features.** For each candidate pair, columns get matched up and any transform between them — scaling, shifting, rounding — gets detected. The resulting pair features cover value overlap, estimated row overlap, names, shapes and alignment: 51 features in total ([results/phase4_validation.json](../results/phase4_validation.json)).

**Models.** Gradient-boosted classifiers handle relatedness, edge type and labels. The direction model is trained on every pair in both orders with opposite targets, and predicts `p = 0.5 + (q(f) − q(swap(f))) / 2` — so swapping the two tables turns `p` into `1 − p`, and identical tables land at exactly one half. Every chance reported is calibrated with cross-fitting, so the calibration numbers are measured on chances the calibrator never saw during training. The direction threshold is set to the most confident one that still keeps the abstain rate within target.

**Graph.** Links become families, and within each family the model directs the edges — falling back on upload dates to break ties whenever the model itself abstains.

## 4. Benchmark

Base tables come from real OpenML tables, each pinned by its sha256 hash. From every base table, a generator applies seeded mutations — row and column subsets, noise, transforms, merges, and chains of these steps — and also builds false friends as hard negatives. Benchmark v2 holds 2445 pairs in total: 1710 for training, 375 for validation and 360 held out for test ([results/benchmark_v2_stats.json](../results/benchmark_v2_stats.json)).

Splits are made by family, never by individual pair: 109 families in train, 20 in validation and 20 in test, so no base table’s family ever shows up in two splits at once ([results/benchmark_v2_stats.json](../results/benchmark_v2_stats.json)). The test split itself was frozen by hash before any model saw training data, and scored exactly once (D-049).

A second benchmark, built the same way but from UCI tables, tests how well things transfer across hubs. And 25 documented families of real tables — pulled from PMLB’s duplicate list, OpenML and UCI — test lineage detection on the real thing, not synthetic data ([results/phase6_real_families.json](../results/phase6_real_families.json)).

## 5. Results

### 5.1 Cross-validation against aims set in advance

Six aims were fixed before any training happened (D-038). Grouped 5-fold cross-validation by base dataset, run on 2085 train and validation pairs, meets every single one of them ([results/phase4_validation.json](../results/phase4_validation.json)):

| Aim | Target | Result | Source |
|---|---|---|---|
| Related F1 | at least 0.85 | 0.9922 | [phase4_validation](../results/phase4_validation.json) |
| Related AUC | at least 0.9 | 0.997 | [phase4_validation](../results/phase4_validation.json) |
| Related calibration error (ECE) | at most 0.05 | 0.0061 | [phase4_validation](../results/phase4_validation.json) |
| Direction accuracy on decided pairs | at least 0.8 | 0.886 | [phase4_validation](../results/phase4_validation.json) |
| Direction abstain rate | at most 0.2 | 0.1986 | [phase4_validation](../results/phase4_validation.json) |
| False friends called related | at most 0.2 | 0.1223 | [phase4_validation](../results/phase4_validation.json) |

Ablations show where the direction signal actually comes from: drop the shape features and direction accuracy on decided pairs falls to 0.7973, while removing names, rows, values or alignment barely moves the needle ([results/phase4_validation.json](../results/phase4_validation.json)).

### 5.2 The frozen test run

The test split has 360 pairs, 288 of them actually related ([results/phase5_test.json](../results/phase5_test.json)). The confidence intervals (`ci95` in the file) are grouped bootstrap intervals over base datasets.

| Method | Related F1 | Related AUC | False friends called related | Source |
|---|---|---|---|---|
| DatasetDNA | 0.9948 | 0.9974 | 0.0833 | [phase5_test](../results/phase5_test.json) |
| SimClone (reimplemented) | 0.9612 | 0.9585 | 0.75 | [phase5_test](../results/phase5_test.json) |
| Value overlap | 0.9628 | 0.928 | | [phase5_test](../results/phase5_test.json) |
| Column-name match | 0.9568 | 0.7843 | | [phase5_test](../results/phase5_test.json) |

DatasetDNA’s related F1 interval runs from 0.9896 to 0.9983 ([results/phase5_test.json](../results/phase5_test.json)). The clearest gap against SimClone shows up on false friends, which SimClone mostly just calls related anyway.

On direction: out of 240 parent pairs, DatasetDNA commits to a decision on 194 of them and gets 0.9278 of those right, abstaining on the remaining 0.1917 — compare that to the naive “bigger table is the parent” rule, which only reaches 0.7716 ([results/phase5_test.json](../results/phase5_test.json)). Edge-type accuracy sits at 0.8944, and the labels’ macro F1 is 0.6886 — siblings still get mistaken for parent pairs fairly often ([results/phase5_test.json](../results/phase5_test.json)).

### 5.3 Real families and other hubs

On the 7 real families the model never saw during training (87 pairs), 0.7011 of related pairs get retrieved as candidates at all, and 0.5632 end up correctly found as links ([results/phase6_real_families.json](../results/phase6_real_families.json)). That’s a sizeable drop from the synthetic benchmark — real-world derivations include steps the generator simply doesn’t simulate, like target changes and re-encodings.

A model trained the same way but on UCI base tables reaches a related F1 of 0.9892 and direction accuracy of 0.8487 on its own frozen UCI test split ([results/phase6_cross_hub.json](../results/phase6_cross_hub.json)).

### 5.4 Family trees, a crawl and scale

On the documented parent-to-child steps of the real families, the tree built with upload dates as a tiebreak draws 8 of them as direct arrows and another 4 as longer paths, gets none of them backwards, and leaves 7 unlinked ([results/phase7_graph_real_families.json](../results/phase7_graph_real_families.json)).

A crawl of 96 OpenML tables scored 214 candidate pairs and linked 5 as parent-child and 6 as siblings ([results/phase8_crawl_related_pairs.json](../results/phase8_crawl_related_pairs.json)).

At 10,005 tables, the candidate index skips 0.999 of all possible pairwise comparisons entirely ([results/phase3_scale_test.json](../results/phase3_scale_test.json)).

## 6. Related work

**Clone detection.** SimClone (Yang et al., arXiv 2407.12802) detects tabular clones from value-similarity features using supervised classifiers, trained on synthetic clones injected into UCI datasets. It only answers clone or not clone — there’s no notion of direction. It was reimplemented straight from the paper to serve as the published baseline here.

**Data discovery.** TabSketchFM (Khatiwada et al., arXiv 2407.01619) and the LakeBench benchmarks find unionable, joinable and subset tables across data lakes. That’s discovery, not lineage with direction, and I skipped it as a baseline since its code licence couldn’t be verified.

**Hand-curated duplicates.** PMLB issue 167 lists duplicate groups by hand, and those groups are what seed the real families used here.

## 7. Limits

- **Synthetic training data.** Real families are a lot harder than the synthetic benchmark suggests (Section 5.3).
- **False friends.** Narrow tables that happen to share names and value domains can still slip through as “related” — the golden false friend C is one such case.
- **Generated tables.** Tables sampled from a model fitted to another table (OpenML’s BNG tables) get called that table’s parent, when really it should be the other way round.
- **Labels.** Sibling and parent pairs get confused fairly often, and a few of the labels are weak overall.
- **Coverage.** The crawl only covers OpenML so far.
- **Licences.** The release package includes tables whose OpenML licence field just says “Public” — that’s an upload-visibility setting, not an actual licence grant (D-082).

Every failure and weak result along the way is logged honestly in `docs/NEGATIVE_RESULTS.md`.

## 8. Reproducibility and privacy

A completely fresh clone, with empty caches, rebuilds every result that can be rebuilt and matches what’s already committed: 33 come out identical, the rest match apart from documented and checked differences, and 7 simply can’t be reproduced by design since they record a live crawl ([results/phase11_reproduce.json](../results/phase11_reproduce.json)). The privacy and security audit passes every one of its checks ([results/phase11_security_audit.json](../results/phase11_security_audit.json)).

The benchmark manifests and sketches are released as a package that never includes cell values (`docs/DECISIONS.md`, D-081 and D-082).
