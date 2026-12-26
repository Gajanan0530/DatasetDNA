# Claims ledger

Every claim the owner may put on a resume. Each row links the committed evidence file and says who wrote the code behind it, taken from `docs/OWNERSHIP.md` and git history (`AI_USAGE.md`). A test (`eval/trace_numbers.py`) checks that every number here matches its evidence file.

**Status: draft by Claude Code, 2026-12-26. Not approved until the owner reviews every row.** The owner may reword, cut or reject any claim.

"Owner" means the 19 owner modules the owner wrote by hand. "Claude Code" means the assistant-written code: tooling, tests, the harness, the API and the UI.

## Claims

| # | Claim (resume wording) | Evidence | Code behind it | Written by |
|---|---|---|---|---|
| 1 | Built a system that infers the lineage of public tabular datasets (relationship type, direction, calibrated confidence and evidence) from their contents alone. | [phase5_test](results/phase5_test.json), [phase7_graph_real_families](results/phase7_graph_real_families.json) | The whole pipeline: owner modules for canonicalization, fingerprints, LSH, alignment, features, models and graph; the harness, API and UI around them | Owner (core modules) and Claude Code (the rest) |
| 2 | Wrote the core algorithms by hand: type canonicalization, salted MinHash column and row sketches, an LSH index, column alignment with transform detection, and pair features. | `AI_USAGE.md` | `datasetdna/canonical/`, `datasetdna/fingerprint/` (except `settings.py`), `datasetdna/index/lsh.py`, `datasetdna/align/`, `datasetdna/features/pair_features.py` | Owner |
| 3 | Designed the models: gradient-boosted relation and edge-type classifiers, a direction model that is antisymmetric by construction, cross-fitted calibration and grouped cross-validation. | `AI_USAGE.md`, `docs/model_cards/` | `datasetdna/models/relation.py`, `direction.py`, `calibrate.py`, `train.py` | Owner |
| 4 | Met all six accuracy aims fixed before training in grouped cross-validation on 2085 pairs: related F1 0.9922, AUC 0.997, calibration error 0.0061, direction accuracy 0.886 with abstain rate 0.1986. | [phase4_validation](results/phase4_validation.json) | Models and features (owner); validation harness (Claude Code) | Owner (models) and Claude Code (harness) |
| 5 | On a frozen test set scored once, reached related F1 0.9948 against 0.9612 for a reimplementation of the published SimClone baseline, and called 0.0833 of false-friend pairs related against SimClone's 0.75. | [phase5_test](results/phase5_test.json) | Models (owner); SimClone reimplementation and test harness (Claude Code) | Owner (models) and Claude Code (baseline, harness) |
| 6 | Predicted direction on the frozen test set with accuracy 0.9278 on decided pairs, against 0.7716 for the "bigger table is the parent" rule. | [phase5_test](results/phase5_test.json) | Direction model (owner); baseline and harness (Claude Code) | Owner and Claude Code |
| 7 | Wrote the evaluation metrics with grouped bootstrap confidence intervals. | `AI_USAGE.md` | `eval/metrics.py` | Owner |
| 8 | Built the family-tree builder: links to families, with upload dates as a direction tiebreak; on documented real families it drew 8 parent-to-child steps as direct arrows and reversed none. | [phase7_graph_real_families](results/phase7_graph_real_families.json) | `datasetdna/graph/builder.py`, `families.py` | Owner |
| 9 | Indexed 96 real OpenML tables with a resumable, rate-limited crawler that stores only salted hashes, sketches and metadata, and passed a privacy audit. | [phase8_index_openml](results/phase8_index_openml.json), [phase8_privacy_audit](results/phase8_privacy_audit.json) | Crawl checkpoint (owner); crawler, adapters and audit (Claude Code) | Owner (checkpoint) and Claude Code (crawler, audit) |
| 10 | Wrote the benchmark mutations (row and column subsets, noise, transforms, merges, false friends) that generate labelled lineage pairs from real base tables. | `AI_USAGE.md` | `benchmark/mutations.py` | Owner |
| 11 | Showed the candidate index avoids 0.999 of pairwise comparisons at 10005 tables. | [phase3_scale_test](results/phase3_scale_test.json) | LSH index (owner); scale test (Claude Code) | Owner (index) and Claude Code (test) |
| 12 | Every result rebuilds from a fresh clone and matches the committed files, with a CI matrix on three operating systems. | [phase11_reproduce](results/phase11_reproduce.json) | `make reproduce`, CI and Docker | Claude Code (the owner may describe directing it, not writing it) |

## Not to claim

- Writing the API, the web UI, the crawler adapters, the evaluation harness, the SimClone reimplementation, the tests, CI or Docker: Claude Code wrote these.
- Results on real families as strong as on the synthetic benchmark: they are not (`docs/NEGATIVE_RESULTS.md`, Phase 6).
- That false friends are solved: the golden false friend C is still called related (`docs/NEGATIVE_RESULTS.md`, Phase 4).
