# Research notes (Phase 0)

Rule for this file: a fact is listed only with the URL it was read from. Anything that could not be read is marked **not verified**. Nothing is filled in from memory.

Read on 2026-12-13 from this cloud session. The session's network blocks arxiv.org, zenodo.org, openml.org, docs.openml.org, openml.github.io and archive.ics.uci.edu, so those sources are not verified yet.

## SimClone (arXiv 2407.12802; replication package Zenodo 7613379)
**Not verified.** arxiv.org and zenodo.org could not be reached. Open items:
- Does the method return direction, or only clone / not clone?
- Which features does it use?
- Is Zenodo record 7613379 really its replication package, and under what license?

Until the license is checked, the Phase 5 baseline is planned as a reimplementation from the paper, with no code reused.

## TabSketchFM and LakeBench (arXiv 2407.01619)
**Not verified.** arxiv.org could not be reached. Whether it is a feasible baseline (code, models and license) is still open. It is a stretch baseline anyway.

## PMLB duplicate datasets: issue 167
Source: https://github.com/EpistasisLab/pmlb/issues/167 (read through a fetch helper).
- State: open. Title "Duplicate datasets", opened October 2022.
- Groups listed in the issue body, names exactly as written:
  - cmc, contraceptive
  - 195_auto_price, 207_autoPrice (also tied to auto)
  - glass, prnn_fglass
  - heart_c, cleve, cleveland_nominal, cleveland
  - heart_statlog (described as a subset of cleve)
  - heart_h, hungarian
  - colic, horse_colic
  - vote, house_votes_84
  - breast_cancer_wisconsin, wdbc
  - australian, buggyCrx, credit_a, crx
  - breast_w, breast
  - diabetes, pima
  - credit_g, german
  - solar_flare_2, flare
  - car, car_evaluation
  - chess, kr_vs_kp
  - satimage, 294_satellite_image
  - 197_cpu_act, 227_cpu_small, 562_cpu_small, 573_cpu_act
  - poker, 1595_poker
- The comments propose a `deprecated` metadata tag and an optional `license` tag. No new pairs were added in the comments.

What this is used for:
- In Phase 1, these groups share a family id, so a family never appears in two splits.
- In Phase 6, they are the starting set for `real_families.yaml`.
- "heart_statlog is a subset of cleve" is a ready-made real ROW_SUBSET case.

## PMLB access
Source: https://github.com/EpistasisLab/pmlb
- Install with `pip install pmlb`, then `from pmlb import fetch_data`.
- `fetch_data(name, return_X_y=..., local_cache_dir=...)` loads one dataset. `dataset_names`, `classification_dataset_names` and `regression_dataset_names` list them.
- Data files are gzip-compressed and tab-separated, with a `target` column. They are stored with Git LFS.
- The repository license is MIT.
- **Not verified:** the license of each dataset, and the exact download host. Git LFS files may be served from a host this session blocks.

## OpenML access
**Not verified.** docs.openml.org and openml.github.io could not be reached. Open items:
- listing and download calls in the `openml` package,
- whether reading needs an API key,
- rate limits and terms of use,
- which hosts serve the files.

## UCI access
Source: https://github.com/uci-ml-repo/ucimlrepo
- Install with `pip install -U ucimlrepo`.
- `fetch_ucirepo(id=...)` or `fetch_ucirepo(name=...)` loads a dataset, and `list_available_datasets()` lists them.
- Each result has `.data.features`, `.data.targets`, `.metadata` and `.variables`.
- The repository license is MIT.
- **Not verified:** the API host it calls, and the license of each dataset. archive.ics.uci.edu could not be reached.

## Follow-up
Re-run these checks once the hosts are allowed (start of Phase 1, D-003).
