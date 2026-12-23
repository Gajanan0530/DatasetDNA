# Research notes

Rule for this file: a fact is listed only with the URL it was read from. Anything that could not be read is marked **not verified**. Nothing is filled in from memory.

History:
- **Pass 1 (Phase 0, 2026-12-13):** arxiv.org, zenodo.org, openml.org and archive.ics.uci.edu were blocked, so only the GitHub sources were read.
- **Pass 2 (Phase 1, 2026-12-13):** run after the `datasetdna` environment allowed those hosts (D-011). Pages were read through a fetch helper.

## SimClone
Sources: https://arxiv.org/abs/2407.12802 and https://arxiv.org/pdf/2407.12802

**What it is**
- Title: "SimClone: Detecting Tabular Data Clones using Value Similarity".
- Authors: Xu Yang, Gopi Krishnan Rajbahadur, Dayi Lin, Shaowei Wang and Zhen Ming (Jack) Jiang.
- Submitted 24 Jun 2024.

**What it outputs**
- The input is a pair of datasets. The output is a binary clone / not-clone result, plus a visualization of where the clone is.
- **It gives no direction.** This confirms the positioning in our spec.

**Method**
- 14 value-similarity features from 6 metrics: Jaccard, TextRank, Simhash, Levenshtein, mean similarity and std-deviation similarity.
- These are computed over row-to-row and column-to-column similarity matrices, reduced with Mean Top-K pooling (K = 10).
- Supervised classifiers: random forest, XGBoost, CatBoost and LightGBM.
- Trained on synthetic clone pairs injected into UCI datasets.
- SHAP values are combined with the similarity matrices to locate the clone.

**Replication package**
- The paper cites https://zenodo.org/record/7613379. It is titled "SimClone Replication Package", license **CC BY 4.0**, DOI 10.5281/zenodo.7613379.
- Files: `readme.md`, `data_process.py`, `visualization.py`, `feature_utils.py`, `train.py` and a large pickle of UCI tables.
- Consequence:
  - CC BY 4.0 allows reuse with attribution.
  - The plan is still to reimplement from the paper (spec). We will cite the package and may compare against it.
  - We will not load the pickle: it is a raw-data dump.

The paper's own headline numbers are not copied here. They are the authors' claims, not our measurements.

## TabSketchFM and LakeBench
Source: https://arxiv.org/abs/2407.01619
- Title: "TabSketchFM: Sketch-based Tabular Representation Learning for Data Discovery over Data Lakes" (Khatiwada et al.). v1 from 28 Jun 2024, revised Aug 2025.
- Tasks: finding unionable, joinable and subset table pairs, and table search.
- Code: https://github.com/ibm/tabsketchfm. LakeBench is cited as https://arxiv.org/abs/2307.04217.
- **Not verified:** the code license. The GitHub API refused that repository from this session, and the paper states no license. It is a stretch baseline (Phase 5).
- **Phase 5 decision:** left out. The license is still not verified, and it answers a different question (discovery: unionable, joinable, subset), not lineage with direction. SimClone is the published baseline instead (D-051).

## PMLB duplicate datasets: issue 167
Source: https://github.com/EpistasisLab/pmlb/issues/167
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
- What this is used for:
  - In Phase 1, these groups share a family id, so a family never appears in two splits.
  - In Phase 6, they seed `real_families.yaml`.

## PMLB access
Source: https://github.com/EpistasisLab/pmlb
- Install with `pip install pmlb`, then call `fetch_data(name, return_X_y=..., local_cache_dir=...)`.
- Data files are gzip-compressed and tab-separated, with a `target` column, stored with Git LFS.
- The repository license is MIT.
- **Not verified:** the license of each dataset.

## OpenML access
**API key**
- https://docs.openml.org/concepts/authentication/ says datasets can be downloaded and inspected "without creating an account". A key is needed only to upload.
- https://docs.openml.org/python/usage/ says a key is "required to access the server". The two pages conflict.
- Plan: read without a key, and ask the owner before adding one (CLAUDE.md rule).

**Rate limits:** none documented on the pages checked. **Not verified.** We will throttle anyway.

**Terms:** https://docs.openml.org/intro/terms/
- There is an honor code: credit and cite the authors.
- Users get a non-exclusive license to use the content for their own research, subject to the uploader's licence.

**File hosts:** https://www.openml.org/api/v1/json/data/31 (credit-g) gives:
- `parquet_url` on **data.openml.org** (allowed in our environment),
- the ARFF `url` on bare **openml.org** (not in our allowlist).

Plan: download Parquet only. The licence field there reads "Public".

## UCI access
- https://archive.ics.uci.edu/dataset/45/heart+disease is licensed CC BY 4.0, DOI 10.24432/C52P4X.
- **Not verified:** a site-wide default license. The license will be recorded per dataset.
- `ucimlrepo` 0.0.7 (source read, not run): `ucimlrepo/fetch.py` calls https://archive.ics.uci.edu/api/dataset and https://archive.ics.uci.edu/api/datasets/list. Files come from https://archive.ics.uci.edu/static/public/... All of these are on one allowed host.

**Checked in Phase 6 (2026-12-23), by direct requests from this environment:**
- `https://archive.ics.uci.edu/api/dataset?id=<id>` returns JSON with `uci_id`, `name`, `repository_url`, `data_url`, `num_instances`, `num_features`, `target_col` and more. It has **no licence field**.
- The licence is on the dataset page (`https://archive.ics.uci.edu/dataset/<id>`, which redirects to a page with a slug) as a Creative Commons link, for example `creativecommons.org/licenses/by/4.0/legalcode`. All 19 UCI tables used in the real-family list show CC BY 4.0.
- `https://archive.ics.uci.edu/api/datasets/list?filter=python` lists the 210 datasets that UCI serves as one CSV (`/static/public/<id>/data.csv`, with a header row).
- UCI's heart disease entry (45) serves only the processed Cleveland file as its CSV. Solar flare (89) stacks its two original files (323 + 1,066 rows). Poker hand (158) stacks train and test (1,025,010 rows).

## PMLB in Phase 6
- `github.com/EpistasisLab/pmlb` files and the PMLB data host were refused by this environment's network (HTTP 403 or 404) on 2026-12-23. PMLB issue 167 is still used as documentation (read in Phase 1). Four PMLB uploads exist on OpenML ("<name>-pmlb" in the description: 40664 car-evaluation, 40702 flare, 40710 cleve, 40711 cleveland-nominal), and those are used.
