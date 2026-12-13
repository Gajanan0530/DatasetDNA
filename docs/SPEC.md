# DatasetDNA spec (condensed)

This file condenses `docs/MASTER_PROMPT.md`. If the two disagree, the master prompt wins, and the gap is logged in `docs/DECISIONS.md`.

## Goal
For any tabular dataset, find its relatives among the indexed datasets from their **contents**. For each link, give:
- the relationship type,
- the direction (which table is the parent),
- a calibrated confidence,
- the evidence.

Metadata such as upload date is only a weak extra signal.

## Scope (v1)
- **In:** CSV and Parquet tables.
  - Core hubs: OpenML, UCI, PMLB.
  - Stretch hubs: Hugging Face. Kaggle only after the owner approves its terms in writing.
- **Out:** images, text, semantic similarity, join discovery.
- **Compute:** CPU only. Default caps are 100 to 2,000,000 rows and 3 to 2,000 columns (`configs/default.yaml`).

## Positioning
- SimClone answers yes or no for a pair of tables, with no direction.
- Aurum, JOSIE and D3L do data-lake discovery.
- TabSketchFM and LakeBench find unionable, joinable and subset tables.

DatasetDNA claims only content-based derivation lineage, for tables on ML hubs, with:
- relationship types,
- direction,
- family trees,
- evidence.

## Taxonomy
Labels are multi-label and point from parent to child. `direction` may be `undetermined`, and the model may abstain.

| Label | Definition |
|---|---|
| EXACT_COPY | Same values after canonicalization. Rows and columns may be reordered. |
| ROW_SUBSET | Child rows are a subset of parent rows (sample, filter, split). |
| COLUMN_SUBSET | Child columns are a subset of parent columns. |
| MERGE | Child is the row-wise concatenation of two or more parents. Evaluated separately. |
| RECODE | Same information, different encoding. |
| NUMERIC_TRANSFORM | Rounding, scaling or standardization, unit change, binning. |
| TARGET_CHANGE | Target relabeled, binarized, or classes merged. |
| NOISE | Values perturbed by noise. Reported separately. |

Edge types: `PARENT_OF` (directed), `SIBLING` (undirected), `UNRELATED`.

## Layers
1. Collectors
2. Canonicalizer
3. Fingerprints
4. LSH candidate search
5. Column aligner
6. Pair features and evidence
7. Calibrated models
8. Graph builder
9. Flask API and web UI
10. Evaluation and tracking

## Non-negotiables
- No number without a committed file under `results/`, stamped with the git SHA and seed.
- Split by base dataset or family. Freeze the test set once, record its hash, and never tune on it.
- Store only salted hashes, sketches and metadata. Never commit data. Evidence shows column names and aggregate statistics only.
- Raw-data exception: D-004.
- No network in tests. Fixed seeds and a fixed salt.
- Ask the owner before adding paid services or keys, downloading more than 1 GB, changing the taxonomy or leaving the spec.
- Builder Mode: see `docs/OWNERSHIP.md`.

## Golden example
Tables A to E. Generator: `tests/golden/generate.py`. Expected results:
- A is the root.
- A is the parent of B, with labels ROW_SUBSET, COLUMN_SUBSET and NUMERIC_TRANSFORM (round to 1,000).
- A is the parent of D, with labels ROW_SUBSET and NUMERIC_TRANSFORM (round to 500).
- B and D are siblings.
- C and E have no edges.

Two tests come in later phases:
- **Scale test:** add 1,000 unrelated tables.
- **Privacy test:** no row-level tuple appears in any output.

## Phases
0. Foundations
1. Benchmark
2. Canonicalizer and fingerprints
3. LSH and aligner
4. Features and models
5. Evaluation
6. Real families
7. Graph
8. Crawler
9. API
10. Web UI
11. Hardening
12. Write-up and release

Each phase has an exit gate and an owner checkpoint (see the master prompt).
