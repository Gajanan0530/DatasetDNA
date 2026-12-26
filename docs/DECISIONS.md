# Decisions

One entry per decision. Each says what was chosen, why, and who decided. Metric targets will be recorded here after the Phase 2 baseline and never moved after seeing test results.

## D-001 Python 3.12 pinned with uv (Phase 0, assistant)
`requires-python = ">=3.12,<3.13"` and `.python-version` = 3.12, as the spec says. The machine default is 3.13; uv installs 3.12 locally. CI uses 3.12 only until the Phase 11 matrix.

## D-002 Branch naming: `Caesar/<milestone>` (Phase 0, owner)
The owner changed the branch prefix to `Caesar`. One branch per milestone: `Caesar/phase-0-foundations`, then `Caesar/phase-1-benchmark`, and so on.

## D-003 Hubs and network access (Phase 0, owner + assistant)
Owner asked for "whichever is better". Choice: keep OpenML and UCI as the primary base-table sources (as the spec says), with PMLB alongside. PMLB alone would be a narrower, less varied benchmark and a spec deviation.
This cloud environment currently blocks openml.org, archive.ics.uci.edu, arxiv.org and zenodo.org. At the start of Phase 1 the assistant will request those hosts through the environment's approval prompt. If refused, fall back to PMLB via GitHub and log the deviation here.

## D-004 Gitignored local cache of public base tables (Phase 0, owner approved)
Exception to "delete raw right after fingerprinting": public, license-checked base tables may be kept in `data/cache/` (gitignored) while building the benchmark and training. `make clean-data` wipes it. Only recipes, hashes and manifests are committed. Crawled hub tables (Phase 8) still follow the delete-after-fingerprint rule.

## D-005 Contract tests for unwritten OWNER modules skip, strict mode fails (Phase 0, assistant)
The spec wants failing tests before the owner implements, and also a green CI exit gate. Resolution: contract test files call `tests.owner.import_owner_module(...)`. A *missing* module skips the file with "OWNER module ... not yet written". `make test-owner` sets `DATASETDNA_STRICT_OWNER=1`, which turns that skip into a failure. A module that exists but fails to import raises its real error; it is never hidden.

## D-006 Package `__init__.py` files are ASSISTANT and stay empty (Phase 0, assistant)
Created empty in Phase 0 so the package imports. They never re-export OWNER code unless the owner asks. The owner may claim any of them.

## D-007 Deny rules name single files, not folders (Phase 0, assistant)
`Edit(/datasetdna/fingerprint/hashing.py)` rather than `Edit(/datasetdna/fingerprint/**)`, so the assistant can still write `__init__.py` and neighbouring ASSISTANT files. `tests/unit/test_ownership_guardrails.py` keeps the deny list and the OWNER table in sync. Proven: a Write to `benchmark/mutations.py` was refused on 2026-12-13 ("File is in a directory that is denied by your permission settings") and no file was created.

## D-008 Golden example details the spec leaves open (Phase 0, assistant)
- Tables are generated in memory from seed 20260101; no data file is committed.
- D is an independent sample of A, so the B/D row overlap is random but recorded in the truth dict.
- Upload years for C and E are not in the spec; chosen as 2020 and 2018. They carry no edge, so the choice does not affect expected results.
- Rounding is half away from zero (not numpy's half-to-even), so the result does not depend on the rounding mode.
- `row_id` in B is drawn from 8-digit integers unrelated to A's index.

## D-009 Formatting is check-only in shared commands (Phase 0, assistant)
`make lint` and pre-commit run `ruff format --check`, never the writing form, so no command the assistant runs can reformat an OWNER file. The assistant formats only its own files, by explicit path.

## D-010 Kaggle is a dataset source, stretch only (Phase 0, owner)
Kaggle would be used for datasets (re-uploads of classic tables are rich real lineage families), not code. It needs an account and API key, its terms restrict scraping and redistribution, and many uploads have unclear licenses. It stays in the stretch backlog and needs the owner's written approval of its terms before any use.

## D-011 Personal cloud environment `datasetdna` (Phase 1, owner approved)
Created through the environment approval prompt on 2026-12-13. It allows only these hosts: www.openml.org, api.openml.org, data.openml.org, docs.openml.org, openml.github.io, archive.ics.uci.edu, arxiv.org and zenodo.org, plus package registries. The Default environment is unchanged. This puts D-003 into effect.

## D-012 Shape of the mutation contract (Phase 1, assistant proposal, open to owner change)
- **Mutations do not choose columns.** The generator passes `column=...`. This keeps each mutation small and easy to test. The randomness inside a mutation covers only sampling, permutations, mappings and noise.
- **`Step.params` hold only the keyword arguments, never cell values.** Recipes committed to `benchmark/manifests/` therefore contain no data. Value mappings live in `Transform.params`, in memory only.
- **ID columns count as EXACT_COPY.** `add_id_column` alone is labelled EXACT_COPY, because the canonicalizer drops ID columns. In `compose`, EXACT_COPY is removed whenever any other label is present. This matches the golden B labels.
- **Missing target values are refused.** `change_target` raises on a target with missing values, rather than inventing a policy for them.

## D-013 OpenML downloads use Parquet from data.openml.org, without an API key (Phase 1, assistant)
- The OpenML data description gives a `parquet_url` on data.openml.org, which is allowed. The ARFF link sits on bare openml.org, which is not.
- OpenML's authentication docs say reading needs no account.
- If a key turns out to be needed, the assistant asks the owner first.

## D-014 `recode_categories` must produce new names (Phase 1, assistant clarification; owner may object)
The owner's first implementation shuffled the existing category names among themselves. That fit the v1 contract wording, which was ambiguous. The test already required new names. The contract now says so explicitly. Reason: a permutation can leave some or all categories unchanged, which would make the RECODE label false in the ground truth.

## D-015 Mutation contract v1.2 (Phase 1, owner agreed in chat 2026-12-13)
These came out of review round 1 of `benchmark/mutations.py`:
- `change_target` relabel must produce new class names. A shuffle left the target unchanged for 91 of 200 seeds in a 2-class check, run during the review and not committed under `results/`.
- `bin_numeric` refuses a constant column.
- Every value mutation refuses a column with no non-missing values.

These are clarifications of what the contract already implied, with tests added:
- Categorical mutations refuse only float columns; integer columns are valid categories.
- Decimal rounding gives clean d-decimal numbers.
- `Int64` input keeps its dtype under `round_numeric`.

## D-016 `round_numeric` widens small integer types (Phase 1, owner decision 2026-12-13)
Rounding can push a value outside a small integer type: `int8` 125 rounded to 10 gives 130. In review round 2, `int8` and `Int8` crashed with unclear errors. The owner chose to widen the column to `int64` (or `Int64` when nullable) when the values no longer fit, rather than refuse. Reason: OpenML Parquet files may use small integer types, and the generator should not crash on them.

## D-017 Editor settings committed (Phase 1, owner asked)
`.vscode/settings.json` makes VS Code format Python with the Ruff extension, using the project's 100-character limit from `pyproject.toml`, and keep the final newline. `.editorconfig` sets the same basics for other editors. Reason: the owner's editor was wrapping lines at 88 characters and stripping the final newline on save, so ruff lint kept failing after it had been fixed.

## D-018 Which licences count as publishable (Phase 1, assistant; owner may object)
Each base table has a `publishable` flag. It says whether its derived artifacts (salted hashes, sketches) may go into a public release. The flag is true only for CC0, public domain and CC BY licences, in any spelling: "CC 0: Public Domain", "CC0: Public Domain" and "CC BY 4.0" all count. Everything else is false, including OpenML's generic "Public", "NA", GPL and non-commercial terms. Reason: the spec says unclear licences default to not publishable. "Public" on OpenML is the upload visibility, not a licence. Building and evaluating locally is unaffected; the flag only gates a public release.

## D-019 Family grouping rules after the first registry build (Phase 1, assistant; owner may object)
The first build grouped tables into families by the same name, the same source URL, or a known-duplicate group. Inspection of the multi-table families found two bugs and one gap:
- The URL normalizer dropped the query string, so different KEEL datasets (`?cod=105`, `?cod=72`) and OpenML search links (`?id=541`, `?id=42737`) looked identical. The query string is now kept.
- Pages that list many datasets (OpenML search, the ChaLearn AutoML portal, the AnalCatData collection, Torgo's regression list) linked unrelated tables, such as nine AutoML challenge datasets. These pages no longer link tables (`GENERIC_SOURCE_URL_PREFIXES`).
- `white_wine`, `red_wine` and `wine_quality` were in different families, although the red and white tables are row subsets of `wine_quality`. They are now one family via a local known-duplicate group.

Kept on purpose: `kc1` with `kc2` and `pendigits` with `optdigits` share a specific source URL in OpenML's metadata. They may be different data. Merging too much only makes a split group bigger. It cannot leak a family across splits, so these stay merged. The rule for families is: when unsure, merge.

## D-020 Full base-table download approved over the 1 GB limit (Phase 1, owner approval 2026-12-13)
The registry's HEAD-measured Parquet total is 1,031,157,768 bytes for 165 tables (`results/phase1_registry_summary.json`). That is over the 1 GB limit, so the assistant asked the owner first. The owner chose to keep Yolanda (`openml:42705`, the largest file) and approved the full download. The files go to the gitignored cache `data/cache/openml/` (D-004) and are never committed. The fetch runs with `--allow-over-budget`.

## D-021 Pair generator design for benchmark v1 and v2 (Phase 1, assistant; owner may object)
- **Recipes, not data.** A manifest line names a base table, mutation steps and seeds. `benchmark/recipes.py` replays it through the owner's `benchmark/mutations.py`. Each manifest also stores a digest of every rebuilt table (`table_digests.json`, from v2), so a later change to the mutation code shows up as a mismatch instead of silently changing the benchmark.
- **Root size cap.** A base table with more than 20,000 rows is sampled once to 20,000 rows (a root step with no label). The sample is the family root, so both sides of every pair share it. Reason: keep generation and later fingerprinting fast. Larger-scale tests come in Phase 3.
- **Pairs per base table:** 6 parent_child, 1 grandparent triple (root, middle, grandchild: two parent_child pairs plus one grandparent pair), 2 sibling, 1 merge, 1 false_friend and 2 unrelated. Mutation chains have 1, 2 or 3 steps (weights 0.5, 0.35, 0.15). 8% of parent_child pairs are exact copies (row and column shuffle only).
- **A grandparent pair has edge PARENT_OF** and kind "grandparent". At pair level, ancestry counts as PARENT_OF. Phase 5's transitive reduction keeps only the direct edges.
- **Merge pairs.** One part of a row split is the parent; the concatenation of both parts is the child. Label MERGE.
- **Unrelated pairs** pair two different families in the same split, so they never cross splits.
- **Splits.** Families are ordered by a salted stable hash (salt `split-v1`), then filled into train, val and test until each holds 70%, 15% and 15% of base tables. This is decided per family before any pair is built. `write_manifest` refuses a family in two splits, and refuses to write into an existing manifest folder.
- **Spot check** draws 30 pairs from train and val only, 5 per kind. It shows column names, dtypes, missing counts and distinct counts, never cell values.

## D-022 Benchmark v2 supersedes v1: realistic false friends (Phase 1, assistant; owner may object)
The assistant's own read of the v1 spot-check sheet (`results/phase1_spot_check_v1.md`, pair 1) showed that v1 false friends were easy to tell apart from the real table:
- Values were drawn from a normal curve, so skewed or bounded columns changed shape.
- The decimal check did not handle float32 storage, so a 3-decimal column became a 6-decimal one (1,000 vs about 19,800 distinct values in that pair).

A model could separate these pairs by distinct counts alone, which would overstate how well it handles hard negatives. v2 adds method `quantile-v2`:
- Columns with at most 50 distinct values keep their observed frequencies.
- Other numeric columns are drawn through their empirical quantile function and rounded to their usual decimals, with a float32-tolerant check.

v1 stays committed and replays exactly, because recipes without a method field use `normal-v1`. v1 is superseded and will not be used for training or evaluation. Nothing was trained or tuned on v1, and its test split was never read. v2 uses the same split salt, so its test families are the same.

## D-023 Phase 2 plan: three fingerprint designs built from the owner's own building blocks (Phase 2, owner approved 2026-12-20)
The owner approved the Phase 2 plan as proposed. The owner writes the 6 OWNER files in 4 module loops: canonical (types, canonicalize), hashing, column sketch, row and table sketch. The building blocks take settings: MinHash or bottom-k, numeric rounding levels on or off, row sampling on or off. The assistant's experiment runs the owner's code under three settings: D1 simple, D2 MinHash plus resolutions plus anchor rows, D3 bottom-k plus resolutions plus threshold rows. It measures containment-estimate error against exact containment, and fingerprint size, on benchmark v2 train and val pairs only. The owner then picks the design. Reason: the chosen design stays fully the owner's code, and the owner does not write three versions.

## D-024 MinHash and bottom-k are hand-written, not taken from `datasketch` (Phase 2, owner approved 2026-12-20)
Both sit on top of the owner's salted hash in `fingerprint/hashing.py`. Reason: about 20 lines each, full control of determinism across platforms, and easy to explain. `datasketch` stays out of the dependencies for now.

## D-025 Default fingerprint size budget: 32 KiB per table (Phase 2, owner approved 2026-12-20)
The experiment also reports 8 KiB and 128 KiB, so the owner can see the trade-off before the design is chosen. Wide tables (up to 1,778 columns in benchmark v2) must shrink the per-column sketch to fit. The column-sketch contract will say how.

## D-026 Contract tests are checked against a throwaway implementation before hand-over (Phase 2, assistant; owner may object)
In Phase 1, two bugs in the assistant's property tests cost the owner time. From Phase 2 on, before handing over a module's tests, the assistant does three things:
- copies the repo to its scratch folder, outside the project;
- writes a quick throwaway version of the module there, runs the tests against it, and plants a few typical bugs to confirm the tests catch them;
- deletes the copy.

The throwaway code is never committed, never placed in an OWNER path and never shown to the owner. It only checks that the tests are correct and achievable. For loop 1, all 125 canonical tests passed against it, and each of the 3 planted bugs failed at least one test. The owner may ask the assistant to stop doing this.

## D-027 The table sketch, not the column sketch, enforces the size budget (Phase 2, assistant; owner may object)
D-025 said the column-sketch contract would say how wide tables shrink. On writing it, one column cannot know the table's width or its other columns. So `column_sketch.py` takes `k` as a setting and reports its exact size with `ColumnSketch.size_bytes()`. `table_sketch.py` (loop 4) picks `k`, and which columns get rounded levels, to fit the budget. Reason: one place decides the budget, and the column sketch stays simple.

## D-028 Row sketch picks rows on coarse hashes and stores coarse and exact hashes (Phase 2, owner chose 2026-12-20)
Numeric cells are rounded to 2 significant figures to form the anchor hash used for picking rows, so most roundings in a child leave row selection unchanged. Each kept row stores both the exact and the coarse hash of every column. Matching uses exact hashes, or coarse ones for columns marked as transformed. Options rejected: exact only (a rounded column breaks row sampling) and coarse only (more false matches). Cost: rows take twice the space.

## D-029 Over-budget tables shrink in a fixed order, then are flagged, never cut (Phase 2, owner chose 2026-12-20)
`table_sketch.py` tries `SHRINK_STEPS` in order: k from 128 down to 16, then rounding levels 12, 6, 3, 0, then rows 256 down to 0, then k = 8. If nothing fits, the sketch keeps every column and sets `over_budget = True`. The experiment reports how many tables are flagged. Option rejected: dropping the columns with the most distinct values until the table fits.

## D-030 How the Phase 2 experiment measures the three designs (Phase 2, assistant; owner may object)
The experiment is `eval/fingerprint_experiment.py`, assistant code, run on benchmark v2 train and val pairs only. It never reads the test split. In each pair, `b` is the child and `a` the parent. Every table is fingerprinted with the owner's `sketch_table`, for D1, D2 and D3, at 8, 32 and 128 KiB. The salt is `index_salt` from the config.

**The truth (oracle).** The truth is worked out from the full tables, not from sketches:
- per shared column name, the share of the child's distinct values found in the parent ("exact");
- the same share after rounding the parent to each step of its full 12-level ladder ("best rounded" is the largest);
- for D2 and D3, the share of child rows whose key appears in the parent. The key uses the shared columns whose true exact containment is at least 0.9, plus numeric columns that only reach 0.9 after rounding, matched on their 2-significant-figure hash. A key must hold at least one column that is not low-cardinality; otherwise the pair gets no row truth, because a key of yes/no columns matches almost any table.

**The estimates.**
- When two sketches ended at different `k`, both are cut to the smaller `k` before `estimate_containment`. This is valid because of the prefix property from loop 3.
- "Best rounded" estimates use only the levels the parent's sketch kept, so the result shows estimation error and the loss from dropped levels separately.
- Row results are also reported for the pairs where both sketches kept rows, because tight budgets shrink a wide table's row sketch to 0 rows.

**Speed.** `sketch_table` redoes its budget-free work (full column sketches and row hashes) on every call, and the three designs hash the same cells. While one table is sketched, the experiment memoizes those owner functions: the two private table helpers, plus `hash_column`, `hash_column_rounded` and `anchor_hashes`, keyed by column name. Each piece of work then runs once. A test checks that the output is identical to plain calls. No OWNER file is changed.

**Very wide tables** (up to 1,637 columns) are kept, not capped. They are slow, so the run saves each base's results in the gitignored data cache and can resume.

**Output.** Only aggregate statistics go to `results/phase2_fingerprint_designs.json`: no column names, no values, no hashes and no salt.

## D-031 Fingerprint design: D3 at 32 KiB (Phase 2, owner chose 2026-12-21)
After the experiment (`results/phase2_fingerprint_designs.json`), the owner chose D3 (bottom-k, rounded levels, bottom-score row sampling) at the 32 KiB budget. D3 had the lowest exact-containment error at every budget (0.0154 at 32 KiB). The row sketch stays as designed for now: the owner did not ask for a smaller row record. Its known limit is logged in `docs/NEGATIVE_RESULTS.md`: at 32 KiB, 55% of usable pairs have no sampled rows on one side. The choice lives in `configs/default.yaml` (`fingerprint.design`, `fingerprint.budget_kib`). `datasetdna/fingerprint/settings.py` (assistant) turns it into the owner's `FingerprintSettings`.

## D-032 Phase 3 plan: three owner loops, then the store, experiments and scale test (Phase 3, owner approved 2026-12-21)
The owner approved the Phase 3 plan as proposed. The owner writes `index/lsh.py` (loop 5), `align/transforms.py` (loop 6) and `align/column_matcher.py` (loop 7). Transform detectors and the matcher work from sketches only, and never rely on column names. The assistant then writes:
- `index/store.py`;
- the recall-at-K experiment (K = 10, 25, 50; train+val only);
- the transform-detection experiment (also with column names hidden);
- the golden tests;
- a scale test from 1,000 up to 10,000 synthetic tables.

Metric targets are proposed at the end of Phase 3, before any test run.

## D-033 Candidate index: inverted index on bottom-k hashes, exact values only (Phase 3, owner chose 2026-12-21)
`index/lsh.py` keeps posting lists from each stored exact-value hash to (table, column). A query scores each table by IDF-weighted shared hashes, best column per query column, summed (contract v1.0). Sensitive (low-cardinality) columns are skipped. Row hashes are not indexed. Options rejected: MinHash LSH banding (Jaccard, not containment, and extra bytes) and LSH Ensemble (most complex, extra bytes). A shared minimum hash is itself a locality-sensitive bucket for Jaccard, so this stays within the spec's "locality-sensitive hashing". Known limit: a child with far fewer distinct values than its parent (more than about k times) may share no stored hash. The recall experiment reports recall by size ratio. LSH Ensemble is the documented fallback.

## D-034 Transform detectors: score every detector, pick the best; noise stays unknown (Phase 3, owner chose 2026-12-21)
`align/transforms.py` runs five detectors (exact, rounded, binned, recoded, scaled). Each returns a score in [0, 1]. The best score wins if it reaches a floor (0.5), otherwise the outcome is "unknown". Exact ties go to the earlier kind in that order. All five scores are kept as evidence and become Phase 4 features. Detectors read sketches only, never names or raw values. Noisy columns get no outcome of their own: they end up as "unknown", as the spec allows for v1. Rejected: rules in a fixed order (the order would decide ties and hide later rules) and a learned classifier (needs Phase 4 training data). Known limits are in contract v1.0, section 8. The Phase 3 detection experiment will measure them.

## D-035 Column matcher: evidence-weighted loop 6 score, scipy assignment (Phase 3, owner chose 2026-12-21)
`align/column_matcher.py` scores every child-parent column pair with the loop 6 result: value evidence (exact, rounded, binned) counts fully, shape-only and count-only evidence (scaled, recoded) is multiplied by 0.8, and "unknown" scores 0. Cells below the floor (0.5) are set to 0 before solving, so a weak pair cannot push out a strong one. The one-to-one assignment that maximizes the total is found with `scipy.optimize.linear_sum_assignment`, as the spec's Hungarian step. Columns are put in an order based on sketch content before solving, so input order never changes the result. Names only separate sketches that are otherwise identical. Rejected: the plain loop 6 score (an unrelated column of the same shape ties with the true partner), a separate new score mix (repeats loop 6), and a hand-written Hungarian algorithm (long, easy to get subtly wrong). New dependencies: `scipy` (runtime) and `scipy-stubs` (dev, for mypy strict). Both are free and open source. Known limit: one-hot columns cannot all be matched one to one (contract v1.0, section 7).

## D-036 Fingerprint store: SQLite with JSON-encoded sketches; the index is rebuilt in memory (Phase 3, assistant; owner may object)
`datasetdna/index/store.py` keeps one SQLite row per table: id, a format version, scalar metadata (source, licence, year) and the `TableSketch` as JSON. JSON keeps 64-bit hashes and floats exact, so a decoded sketch equals the original (tested for D1, D2 and D3). The owner's `CandidateIndex` stays in memory and `SketchStore.build_index()` rebuilds it, so the index needs no file format of its own. Metadata values must be scalars, and a test scans the database file for the golden tables' text values. The spec's Parquet part (canonical tables) is not needed yet: raw and canonical tables are deleted after fingerprinting. Rebuilding is one `add` per table; the scale test reports its time.

## D-037 Phase 3 experiments: one corpus, three measurements (Phase 3, assistant; owner may object)
**Corpus.** `eval/phase3_corpus.py` sketches every distinct train+val table of benchmark v2 once, at the chosen settings (D-031), into one `SketchStore`. Each PARENT_OF child also gets a copy with its column names replaced by seeded meaningless names (`h000`, ...). Column-level truth comes from the recipes, not the data: each step records where each column came from and what was done to it. Raw tables are deleted after sketching; only sketches, row counts and the truth (column names and numeric parameters, no category values) are kept, in the gitignored data cache. Sketching memoizes the owner's value hashing within one worker; a test checks that the sketches are unchanged. The test split is never touched.

**Recall** (`eval/candidate_recall.py`). All non-hidden tables go into one index. Each child of a parent_child, grandparent or merge pair is queried with the full ranking, and the rank of its true parent is recorded: recall at K = 1, 5, 10, 25, 50, mean reciprocal rank, and the share of queries where the parent got no score at all. Broken down by pair kind, by child/parent row ratio, by label, and averaged per base dataset (wide bases have many pairs). False-friend pairs are reported separately: there, finding the real table is a failure Phase 4 must undo.

**Transform detection** (`eval/transform_detection.py`). `match_columns(child, parent)` on each true pair, compared with the truth: partner accuracy per truth kind, recall of new columns, precision and recall of dropped columns, a confusion matrix of truth kind against the detected kind (only where the partner is right), and how often the found rounding step or bin count equals the truth. Also with the hidden-name copy. A ROUNDED result without a step (the fallback) counts as a parameter miss.

**Scale** (`eval/scale_test.py`, `tests/golden/test_scale.py`). The golden tables plus N generated unrelated tables (N = 1,000 in CI; 1,000 and 10,000 in the committed result). The generated tables are deliberately plausible (age-like integers, 0/1 flags, money-like amounts, small category sets) so that chance containment happens. A must rank in the top K = 10 for B and for D.

All three write aggregates only: no table names, column names, values or hashes.

## D-038 Metric targets (Phase 3, proposed by the assistant, approved by the owner 2026-12-22)
Proposed before any run on the frozen test split. The owner approved them with Phase 3 on 2026-12-22. They are never moved after seeing test results. Phase 3 values come from train+val (`results/phase3_*.json`); targets sit near them, because the test split has unseen bases.

**Candidate search (Phase 3 modules, measured once on test):**
- recall@25 over lineage pairs at least 0.80 (train+val: 0.8181);
- comparisons avoided at K = 25 at least 0.98 (train+val: 0.9888);
- scale: A in the top 10 for B and D with 10,000 generated tables (holds: ranks 2 and 4).

**Alignment:**
- partner accuracy averaged over bases at least 0.80 (train+val: 0.8233);
- new-column recall at least 0.80 (train+val: 0.8505).

**Models (Phase 4; no baseline yet, so these are aims, to be confirmed or lowered by the owner before Phase 4 training):**
- related vs unrelated: F1 at least 0.85 and AUC at least 0.90, mean over 5 group-folds;
- direction accuracy at least 0.80 on non-abstained pairs, with an abstain rate of at most 0.20;
- calibration: ECE at most 0.05;
- false friends: at most 0.20 of false-friend pairs predicted related.

## D-039 Phase 4 plan: five owner loops, XGBoost, offline W&B (Phase 4, owner approved 2026-12-22)
The owner approved the Phase 4 plan. The owner writes `features/pair_features.py` (loop 8), `models/relation.py` (loop 9), `models/direction.py` (loop 10), `models/calibrate.py` (loop 11) and `models/train.py` (loop 12), in that order. Owner choices:
- **XGBoost** for the relation and direction models (rejected: LightGBM, the spec's other option);
- **ECE and Brier score live in `calibrate.py`**; other metrics use scikit-learn; `eval/metrics.py` stays in Phase 5;
- **W&B offline only** (`WANDB_MODE=offline`): run logs go to a local, gitignored folder; no account and no key.

Validation is 5-fold cross-validation over train+val, grouped by base dataset, with a fixed seed. The test split is not touched in Phase 4. Each PARENT_OF pair is used both ways round for the direction model. Benchmark tables have no real upload dates, so date features are left out of training for now. The assistant writes the feature harness, baselines, the validation report, the W&B wrapper, SHAP evidence text, model cards and the golden Phase 4 test. New dependencies, added when needed: `xgboost`, `scikit-learn`, `shap`, `wandb`.

## D-040 Pair features: two direction blocks plus differences, log-distinct weights, NaN when missing (Phase 4, owner chose 2026-12-22)
`features/pair_features.py` returns 51 named features in a fixed order (contract v1.0). Every directional feature is computed twice: `ab_*` treats a as the parent, `ba_*` treats b as the parent, and key ones also appear as `diff_* = ab_* − ba_*`, so the direction signal is explicit and swapping the tables swaps the blocks. Per-column summaries are weighted by `log(1 + n_distinct)`, so yes/no columns count far less than rich ones (the spec's "weight rare values over common ones", pair-local). A feature that can't be computed is `NaN`, which XGBoost handles natively. Five groups for ablations: value, alignment, rows, shape and names; only the names group reads column names. Rejected: one symmetric block plus a separate direction function (two lists to keep in step), plain unweighted summaries, and sentinels with flags.

## D-041 Relation model: one edge model plus label models on parent pairs, both orders averaged, no class weights (Phase 4, owner chose 2026-12-22)
`models/relation.py` (contract v1.0) trains one 3-class XGBoost edge-type model (PARENT_OF, SIBLING, UNRELATED); "related" is `1 − P(UNRELATED)`, so the two can never disagree. Eight yes/no label models learn only from PARENT_OF pairs and answer "if parent–child, which changes". The benchmark always lists the parent first, so a model could learn the order as a shortcut: every row is used both as given and swapped in training (swapping is a pure rearrangement of loop 8's columns, `swap_features`), and predictions average both orders, so the output never depends on which table comes first. No class weights; loop 11 calibrates. A label with a single class in the training data becomes a constant. Rejected: separate yes/no models for everything (related and edge type could contradict), a "bigger table first" rule (it partly decides the parent for the model), and balanced weights (skewed probabilities).

Dependencies: `scikit-learn` and XGBoost. On Linux and Windows the CPU-only build `xgboost-cpu` is used, because the default `xgboost` wheel pulls in a 205 MB GPU library (`nvidia-nccl`) on Linux; macOS keeps `xgboost`, which has no such dependency and for which `xgboost-cpu` has no wheel. Both install the same `xgboost` module. scikit-learn ships no type information, so mypy skips its imports (`pyproject.toml` override). XGBoost is imported from `xgboost.sklearn`, which mypy strict accepts.

## D-042 Direction model: train both ways, average both ways, all PARENT_OF pairs, threshold passed in (Phase 4, owner chose 2026-12-22)
`models/direction.py` (contract v1.0) trains one binary XGBoost model on each pair as given and swapped, with opposite targets, and predicts `p = 0.5 + (q(f) − q(swap(f))) / 2`. Swapping the tables then turns `p` into `1 − p` by construction, and identical tables score exactly 0.5, so content that can't show a direction is left undetermined. All PARENT_OF pairs train it (parent_child, grandparent, merge). The abstain rule is a separate function `decide(p, threshold)`; loop 12 picks the threshold on calibrated chances (loop 11) to keep the abstain rate at most 0.20 (D-038). The module reuses loop 9's `XGB_PARAMS` and `swap_features`. Rejected: predicting once without averaging (the two orders could disagree), parent_child pairs only (less data, unseen cases), and a hand-set threshold constant (set before calibration).

## D-043 Calibration: Platt everywhere, ECE with 10 equal-width bins, symmetric option for direction (Phase 4, owner chose 2026-12-22)
`models/calibrate.py` (contract v1.0) calibrates each yes/no output with Platt scaling, `expit(a · logit(p) + b)`, fitted with scikit-learn's `LogisticRegression` (`alpha = 1e-4`, a very light penalty that keeps `a` finite on separable data). It is stable for rare labels (82 positives) where isotonic regression would make a jagged staircase. ECE uses 10 equal-width bins, `p = 1.0` going into the top bin; the bin count stays a parameter. Brier score and per-bin reliability data sit alongside. For direction, a symmetric calibrator drops the intercept, so `p(swap) = 1 − p` and exactly 0.5 survive calibration; it also fits on the mirrored copies, which guarantees both classes are present (direction data can be all "a is parent"). Rejected: isotonic everywhere (overfits rare labels), an isotonic-or-Platt rule (an extra rule for little gain at these sizes), 15 bins (thin bins), equal-count bins (edges move between runs), and ordinary calibration for direction (exact copies would stop scoring 0.5).

`scikit-learn` is now pinned to 1.10 or later, because the contract uses `alpha`, which replaced the deprecated `C` in 1.10.

## D-044 Training: cross-fitted calibration, highest threshold within the abstain budget, pickle plus JSON sidecar (Phase 4, owner chose 2026-12-22)
`models/train.py` (contract v1.0) runs seeded 5-fold GroupKFold by base dataset over train+val, giving every pair out-of-fold chances from models that never saw its base. Calibration is cross-fitted: for fold k, calibrators are fitted on the other folds' out-of-fold chances, so the calibrated chances the report uses are honest too; the final calibrators are fitted on all out-of-fold chances. A label whose calibrator can't be fitted (one class or one distinct chance) keeps its raw chances. The direction threshold is the highest of 0.50, 0.51, … 1.00 whose abstain rate on cross-fitted calibrated direction chances is at most 0.20 (D-038), falling back to 0.50 if none qualifies. The final bundle (relation and direction models trained on all train+val, calibrators, threshold, feature names, seed, code version) is saved as one pickle plus a JSON sidecar; `load` checks the sidecar's version and feature list before unpickling, and `predict` refuses a bundle whose feature list differs from today's (the loop 8 explain-check note). Rejected: one calibrator fit reported on its own data (flattering ECE), the lowest threshold reaching 0.80 accuracy (abstains less but needs a fallback rule), and JSON-only saving (safer to share, much more code). The pickle is for this project's own files only. Known limit: the threshold is picked on the same out-of-fold chances used to report direction accuracy, so that number is slightly optimistic.

## D-045 Phase 4 grouping: folds group by the base dataset of table a (Phase 4, assistant, 2026-12-23)
The Phase 4 harness (`eval/phase4_features.py`) gives each pair the group of its table a's base dataset (`a.base_id`). The benchmark puts the parent first, so for PARENT_OF pairs this is the parent's base. Unrelated pairs borrow table b from another base (278 of 417), and siblings and false friends can do the same; joining a's and b's bases with union-find chains every base of a split into one component, which would leave a single group. Known limit: an unrelated pair's table b can share its base with pairs in another fold, so a model may have seen b's base during training. That makes unrelated pairs a little easier, not related ones; the related scores the spec cares most about stay leak-free.

## D-046 SHAP evidence from XGBoost's built-in TreeSHAP, not the `shap` package (Phase 4, assistant, 2026-12-23)
`datasetdna/models/evidence.py` (assistant file) gets SHAP values from XGBoost's `pred_contribs=True`, which computes exact TreeSHAP values for tree models. The `shap` package would give the same numbers for these models but adds compiled dependencies (numba, llvmlite); D-039's planned `shap` dependency is therefore dropped. Both models score a pair in both orders, so the evidence does too: swapped-order SHAP values are mapped back to the original feature names (the swap is a permutation of columns). "Related" reasons are the negated SHAP values of the edge model's UNRELATED score, averaged over both orders; "direction" reasons are the direction model's values on the pair minus those on the swapped pair. Values are log-odds before calibration, used only to rank reasons. Each reason quotes one aggregate feature value; the text names tables only as A and B. A test scans evidence built from the golden tables for row tuples (two or more cells of one row) and for any text cell value. The module reads the owner models' fitted XGBoost attributes (`RelationModel._edge_model`, `DirectionModel._model`) and fails with a clear error if they are missing.

## D-047 Offline W&B and trivial baselines (Phase 4, assistant, 2026-12-23)
`eval/tracking.py` logs a run's settings and summary numbers to `data/cache/wandb/` with W&B in offline mode; it never needs an account, a key or the network (a test blocks every non-local socket). `wandb` is a dev dependency, because only experiment scripts use it. The baselines (`eval/baselines/trivial.py`) are the spec's three trivial heuristics, each one score: column-name Jaccard, a shape match (column-count ratio times row-count ratio), and value overlap (the larger of the two weighted containments). Each baseline's cut-off is tuned for F1 on the training folds and applied to the held-out fold, on the same grouped folds as the model. The direction baseline calls the bigger table the parent (rows, then columns).

## D-048 Phase 4 approved; golden false friend C kept as a known limit (Phase 4, owner approved 2026-12-23)
The owner reviewed `results/phase4_validation.json` and approved Phase 4. All six D-038 aims are met in grouped cross-validation on train+val. The frozen bundle is the one whose SHA-256 is recorded in that file (`c8cf8b70…`); Phase 5 scores the frozen test split with it, unchanged. Golden false friend C is predicted related (0.8733, `results/phase4_golden.json`). It stays a known limit, logged in `docs/NEGATIVE_RESULTS.md` and the relation model card; `test_false_friend_and_unrelated_score_low[C]` is left failing where the bundle exists, not skipped. Distribution-shape features (a feature v2) remain an option for a later phase. Rejected for now: a feature v2 loop before Phase 5.

## D-049 Phase 5 plan: metrics loop, SimClone, one guarded test run (Phase 5, owner approved 2026-12-23)
The owner approved the Phase 5 plan. The owner writes `eval/metrics.py` (loop 13): yes/no and per-label scores, direction accuracy and abstain rate, fold mean and spread, and a bootstrap interval for the test run. The assistant writes the test-split corpus, a SimClone reimplementation from the paper (row and column caps logged as a deviation), the single test run, figures, error analysis and `make eval`. The test run happens once, after loop 13 closes and the owner says "go". It refuses a bundle other than D-048's, a test manifest whose hash differs from `TEST_FROZEN.sha256`, and a second run (a re-check mode only confirms identical numbers). Feature-group ablations stay in cross-validation; the test set scores only the frozen model and the baselines. New dev dependency: `matplotlib`, for figures built from the committed JSON.

## D-050 Metrics: base-level bootstrap, None when undefined, skip undefined redraws (Phase 5, owner chose 2026-12-23)
`eval/metrics.py` (contract v1.0) gives yes/no scores, per-label and macro F1, direction accuracy and abstain rate, fold mean and spread, and a bootstrap interval. Owner choices:
- **the bootstrap redraws whole base datasets** (cluster bootstrap) with a percentile interval, because the 360 test pairs come from only 24 bases and pairs of one base are not independent;
- **an undefined score (0/0) is `None`**, never 0 or NaN;
- **a redraw whose score is undefined is skipped**, and the count of valid redraws is reported.
F1 is `2·tp / (2·tp + fp + fn)`, so it is 0, not undefined, when positives exist but none is found. Fold spread is the population standard deviation, as in the Phase 4 report. The bootstrap's steps (sorted group order, one seeded generator, `integers(0, k, size=k)` per redraw) are fixed in the contract so results reproduce exactly. Rejected: pair-level redraws (too narrow), redraws stratified by edge type (splits a base's pairs), NaN (slips into averages), raising (normal case), counting undefined as 0 (biased), redrawing until defined (can loop).

## D-051 SimClone reimplemented from the paper, with six logged deviations (Phase 5, assistant, under D-049)
SimClone (Yang et al., arXiv 2407.12802) is the published baseline. It is rebuilt from the paper in `eval/baselines/simclone.py`; the replication package (CC BY 4.0) is cited, not copied, and its data pickle is never loaded. As in the paper: string and numeric parts, row-to-row and column-to-column matrices, 7 metrics, Mean Top-K pooling (K = 10), the first 60 columns, a random forest. Deviations, where the paper leaves a gap or the cost is too high:
1. at most 200 rows per table (paper: 4,000), chosen by a salted hash of row content so shared rows are chosen in both tables;
2. Simhash (64-bit) and Levenshtein as `1 − normalized distance`; Levenshtein strings cut at 1,000 characters;
3. TextRank's keyword step is unspecified, so distinct cell values are used, and the overlap is divided by `log(1 + |S|)` terms (the paper's `log|S|` is 0 for one value);
4. mean and SD similarity `1 − |a − b| / |a + b|`, 1 when both are 0 and equal, else 0;
5. numeric Jaccard on exact floats; missing cells left out;
6. Mean Top-K takes `min(K, shorter side)` entries, since two identical 2-column tables otherwise score 0.5.
It answers related or not only, so it is compared on related metrics, with the same grouped folds as `models/train.py`. New dev dependency: `rapidfuzz` (Levenshtein). Only the 14 pooled numbers are stored.

## D-052 Hashing contract v1.2: `round_to_step` stays finite for subnormal values (Phase 5, owner fixed 2026-12-23)
Sketching the test split failed on 21 of 360 pairs: a subnormal value made `anchor_value` ask `round_to_step` for a step near `1e-310`, and `np.round(..., 310)` overflowed to NaN. The owner chose to fix the module rather than score the pairs as unsketched. v1.2 requires a finite result for every finite input, and a result identical, bit for bit, to v1.1 wherever v1.1 was finite. So every train+val sketch, and the frozen bundle (D-048), is unchanged. Owner's fix: skip the decimal snap when `10 ** decimals` would overflow. Rejected: counting the 21 pairs as cautious "unrelated" answers (it would have left a crash in Phase 9 uploads).

## D-053 `make eval` checks reproduction and never rescoring the test split (Phase 5, assistant, under D-049)
`make eval` reruns every evaluation step into a scratch results folder (`DATASETDNA_RESULTS_DIR`) and compares each result with the committed file, the provenance stamp aside, and each figure byte for byte. It writes nothing under `results/` and restores `docs/FAILURE_GALLERY.md`. The single test run is only re-checked with `--rerun-identical`; later steps read the committed `results/phase5_test.json`. A Phase 4 validation rerun keeps the frozen bundle (D-048): it no longer saves over it, and it refuses to continue unless the retrained model predicts exactly what the frozen one does (the files can differ in bytes, since a bundle records its git commit). Figures are built from committed JSON only, so they need no data. `make eval-write` regenerates the files on a clean tree. LakeBench and TabSketchFM stay out: the code license is still not verified, and they address discovery, not directed lineage.

## D-054 Phase 5 approved (Phase 5, owner approved 2026-12-23)
The owner approved Phase 5 after the Windows run (1,314 passed, 7 skipped). Accepted with it: the single test run in `results/phase5_test.json` is final and is never re-scored; the weak spots (siblings called parent-child, TARGET_CHANGE and RECODE, an abstain interval that reaches past 0.20) stay logged in `docs/NEGATIVE_RESULTS.md`. On a machine without the local caches, `make eval` checks only the figures; the full check needs the caches (rebuilt by `make reproduce`, Phase 11).

## D-055 Phase 6 plan: real families, a UCI-trained cross-hub model, 30 hand-checked edges (Phase 6, owner chose 2026-12-23)
The owner approved the Phase 6 plan and chose:
- **cross-hub as the spec writes it:** a second model is trained on a benchmark built from UCI base tables, with the owner's `train.py` unchanged, and tested on real OpenML families. The frozen Phase 4 model is scored on the same families for comparison. The Phase 5 test split is not scored again (D-049);
- **sources: OpenML and UCI.** PMLB's data host is refused by this network; its issue 167 is still used as documentation;
- **leakage: every family is scored, reported in three groups:** a member in the OpenML train or val bases, a member in the test bases, or no member in the registry;
- **a hand check of the top 30 edges** by the owner, for precision@30.


## D-056 Real-family ground truth: evidence rules and leakage groups (Phase 6, assistant; owner to review the list)
`benchmark/real_families.yaml` holds 25 families, 116 tables (97 OpenML, 19 UCI), with 299 within-family pairs and 20 documented parent-to-child steps. `benchmark/real_families.py` loads it and refuses ambiguous truth: a table in two families, a derivation outside its family, an unknown label or evidence code, an excluded table that is also a member.
- **Evidence:** every family has at least one published link: PMLB issue 167, the same OpenML name at a later version, a description or `original_data_url` that names the other table, or a "-pmlb" upload. The wine family's link is this project's own finding (D-019) plus UCI's page, and is marked `local`.
- **What is scored:** every pair inside a family counts as related. A direction (and a label, when the text names the change) is scored only for the 19 derivations, each with the quoted source sentence: mostly "Binarized version of the original data set (see version 1)", which is a TARGET_CHANGE from version 1.
- **Left out on purpose:** optdigits with pendigits, and kc1 with kc2. The registry merged them only because they share a source URL (D-019, "when unsure, merge"). Here a false family would count as a missed link, so they stay out. Poker 354 and 1595 have no Parquet file.
- **Leakage groups (D-055):** `train_val` if a member was a train or val base of the frozen model (15 families, 200 pairs), `test` if a member was a test base (3 families, 12 pairs), else `unseen` (7 families, 87 pairs). The headline uses `unseen`. Results are also given per family, because cpu_activity alone has 78 pairs.
- **Four members added after a check (2026-12-23):** the first draft missed four benchmark bases: mfeat-pixel (40979), solar_flare (44966), cpu_activity (44978), and Satellite (40900), which its description documents as a relabelled sample of Statlog Landsat. Adding them moved solar_flare and cpu_activity from `unseen` to `train_val`. A test now fails if a base shares a specific source page with a family member but is not listed.
- **Weak spots, flagged for the owner's review:** openml:43063 (same name and shape as Pima, but its description links a different UCI page); heart_statlog in the Cleveland family (issue 167 says "subset", no firm direction).

## D-057 UCI sources: licence filter, raw-file deletion and the no-overlap rule (Phase 6, assistant)
- **Client:** `datasetdna/collectors/uci.py`. Metadata from the UCI API. The licence is read from the dataset page, because the API does not return it. Only open licences are used (CC BY 4.0, CC0); any other licence, or none, means skip. Only CSV files UCI serves directly are read (`/static/public/<id>/data.csv`, header row required). Anything else is skipped and counted, never guessed. Rate: one request a second, with backoff.
- **Real-family members** (OpenML and UCI) are downloaded one at a time, sketched, and the raw file is deleted at once, in a `finally` block, also when sketching fails. The run refuses to finish if any raw file is left. Only metadata goes to the committed `benchmark/real_family_tables.yaml`.
- **How the index sketches tables:** family members are always sketched whole. Other benchmark bases over 20,000 rows are sketched as the same seeded sample that was their benchmark root (`ROOT_MAX_ROWS`, `benchmark/generate.py`), which is how the frozen model saw them; they are only distractors in the index. Bases that are family members (diamonds, 53,940 rows) are sketched whole, because two different samples would break the pair. The reason is time: three such bases took over 30 minutes each to sketch whole. Value hashes are memoized as in Phase 3, which leaves the sketches unchanged. Albert and helena are left out (truncated files on OpenML, as in Phase 1).
- **UCI base tables for the cross-hub model** (`benchmark/uci_tables.yaml`) are cached as Parquet in `data/cache/uci/`, under the same benchmark-generation exception as the OpenML bases (D-004), and never committed.
- **No overlap with the OpenML side.** A UCI dataset may not train the cross-hub model if it is a real-family member, if any OpenML benchmark base links its UCI page (old `ml/datasets/<name>` links are matched by normalized name, new `dataset/<id>` links by id), or if its name matches an OpenML base or real-family table. Otherwise the cross-hub test would test on its training data. Tests check the rule, and that every UCI family member is refused.
- **Benchmark:** `benchmark/manifests/v3-uci/`, built by the unchanged generator. The model trains on its train and val splits with the owner's `train.py` unchanged (same seed, folds and threshold rule, D-044). Its v3-uci test split is scored once, as an in-domain check. Its bundle is protected the same way as the Phase 4 one (D-048): a rerun must predict exactly what the saved bundle predicts.

## D-058 Hand-check protocol (Phase 6, owner's checkpoint)
- **The list:** the 30 candidate pairs the frozen model scores most related (by calibrated p, whether or not p >= 0.5: precision@30 is over the ranking), among pairs **not** in the documented list and not in an `excluded` group. The list is fixed by `eval/phase6_real_families.py` before any verdict is written, and is not re-drawn afterwards.
- **The sheet:** `docs/HAND_CHECK.md` gives, per edge, both tables' names, sizes and source links, the model's confidence, edge type and direction, and its top aggregate reasons. No cell values.
- **Verdicts:** the owner writes them in `benchmark/hand_check.yaml`: `related: yes | no | unsure`, `parent:` when a source says which came first, and a short note. The owner judges from the public descriptions and links, not from the model's reasons alone.
- **Scoring:** `eval/phase6_hand_check.py`. Precision@30 counts `yes` as right and `no` as wrong. `unsure` is reported apart: the main number leaves it out, and a strict number counts it as wrong. Wilson 95% intervals. The script refuses to score until every edge has a verdict, and refuses an edge that is not on the sheet.

### D-059: Hand check done; two family entries kept after the owner's review (2026-12-23)
- **Hand check:** the owner judged all 30 edges in `benchmark/hand_check.yaml` from each dataset's OpenML source record. 10 yes, 20 no, 0 unsure, no parent stated. The assistant copied the owner's uploaded file into the repository unchanged.
- **openml:43063 stays in the Pima diabetes family.** Its source link points at the older UCI "Diabetes" study, which the owner flagged as a wrong link. Its content settles it: 768 rows x 9 columns, and against openml:37 the column names match and the value and row containment are 1.0 both ways. That makes it a copy of Pima.
- **heart_statlog stays in the Cleveland family.** The owner's review: the Statlog project repackaged a 270-row subset of Cleveland without the attribution, and the page's silence does not contradict issue 167. No direction is scored.
- **The family list is not changed after seeing results.** The owner judged the Cleveland-with-Hungarian pairs as related (one 1988 donation from four hospitals). The list keeps them as two families, as drafted before the run. Merging them now would change the ground truth after seeing the scores. Those pairs count as true positives only in precision@30.

### D-060: Phase 6 approved; two follow-ups agreed (owner, 2026-12-24)
- **Approved:** the owner approved Phase 6 on 2026-12-24.
- **Follow-up 1, search for low-cardinality tables:** the owner wants a privacy-safe way to index them. The change touches OWNER modules (canonical, LSH), so it runs as an OWNER loop (brief, contract, failing tests, owner implements), in a phase the owner picks. It must not store raw or guessable values: a salted hash of a value with few possible values can be guessed by trying them all, which is why these columns are sensitive today.
- **Follow-up 2, renames and target changes in the recipes:** the owner agreed. Two guards: (a) the recipes change only synthetic copies; real tables are never edited. (b) The change is informed by the Phase 6 failures, so later real-family scores are no longer a clean test. They will be reported as "after changes informed by Phase 6", next to the committed Phase 6 numbers, and judged mainly on families added after this date. The frozen Phase 5 test split is never re-scored (D-049); a new benchmark version gets its own frozen test.
- **Still open from Phase 5:** on Windows the five figures redraw with different bytes from the Linux ones (same matplotlib 3.11.2 from `uv.lock`, bundled font). Cause not yet known.

### D-061: Figure bytes are compared only on Linux (2026-12-24)
- **Found:** the owner's Windows run redraws all five figures with different bytes, with the same matplotlib (3.11.2, `uv.lock`) and the bundled DejaVu Sans font. In `label_f1.png`, about 5% of pixels differ: text and line edges land one pixel apart. The data is the same.
- **Tried:** allowing one-pixel shifts, and matplotlib's RMS image comparison. The Windows-vs-Linux RMS is 26.2, larger than a bar made 0.03 longer (2.6) or a missing label (3.1). No tolerance would pass Windows and still catch real changes.
- **Decision:** `make eval` compares figure bytes on Linux only (the platform the committed figures and CI use). Elsewhere it draws them, which checks they render from the committed JSON, and says it did not compare them. The numbers behind every figure are in committed JSON, and those are checked in full where the caches exist.

### D-062: Phase 7 plan: golden gate without C, upload-date tiebreak, a DAG (owner, 2026-12-24)
- **Golden gate:** checked on the graph built from A, B, D and E. A separate test records where the false friend C lands, as the known limit in D-048. No graph rule is tuned to fix C. (The frozen model gives A–C related 0.873 with no direction, and C as parent of D at 0.998.)
- **Upload dates break ties:** when the model abstains on a PARENT_OF edge and both tables have different upload dates, the older table becomes the parent. The link is marked `direction_source="upload_dates"`, and its confidence is p_related times the model's own probability for that orientation. Known risk: a copy uploaded before its source is called wrong. Benchmark tables have no dates, so benchmark scores don't change. (Rejected: a veto only, or no dates.)
- **The graph is a DAG:** a table may have several parents (MERGE). Cycles are broken by dropping the weakest arrow; transitive arrows are dropped but kept as evidence.
- **Work split:** the owner writes `graph/builder.py` (loop 14) and `graph/families.py` (loop 15). The assistant writes the schema, pipeline, storage, golden and property tests, and the real-family graph report. New dependency: `networkx` (in the spec stack), with `types-networkx` for mypy.

### D-063: Graph schema v1 (2026-12-24)
- `datasetdna/graph/schema.py` holds Pydantic v2 models, frozen and with no extra fields: the inputs `Node` and `Edge`; the builder's output `Dag` (parent, undirected, dropped and ancestor links); the families' output `Families`; and `Graph`, which joins the two.
- The JSON Schema is committed as `docs/schemas/graph-v1.json`. A test fails if the models drift from it, so a change means a new version.
- No field holds a cell value: nodes carry hub metadata, and edges carry probabilities, labels and aggregate evidence sentences.

### D-064: Builder design choices (owner, 2026-12-24)
- **A. Cycle breaking:** the weakest arrow lying on any cycle, across the whole graph, goes first; repeat until none is left. Ties within `ABS_TOL` go to the smallest (parent, child). (Rejected: one cycle at a time, which depends on the search order.)
- **B. networkx:** allowed in `graph/builder.py`. (Rejected: hand-written graph searches.)
- Contract `docs/contracts/builder.md` is v1.0.

### D-065: Families design choices (owner, 2026-12-24)
- **A. Lone tables:** a table with no links is a family of one, its own clear root. Every table has a family. (Rejected: no family.)
- **B. Family id:** `"fam:"` plus the smallest member id. Deterministic and readable; it changes when a smaller table joins, which is acceptable until Phase 8's incremental updates. (Rejected: a hash of the member list.)
- Contract `docs/contracts/families.md` is v1.0.

### D-066: Schema v1 enforces sorted pairs (2026-12-24)
- `UndirectedLink` and `SiblingPair` now refuse `a >= b`. The docstrings already promised `a < b`; nothing checked it, and the loop 15 review found that an unsorted SIBLING link could give the same sibling pair twice.
- The exported JSON Schema is unchanged (validators are not part of it), so this stays schema v1. Every graph `build_dag` and `build_families` produce already met it.

### D-067: Phase 7 approved; answers to its open questions (owner, 2026-12-24)
- **Phase 7 approved** by the owner.
- **Heart families (the recommended choice):** the real-family list stays as it is, with Cleveland and Hungarian as separate families. The graph merging them is logged as a known merge in `docs/NEGATIVE_RESULTS.md`. Reason: changing the list after seeing the graph would fit the evaluation to the results (D-059). A later list version may join them only on new documentary evidence, not on this result.
- **UCI dates:** Phase 8 fetches UCI donation dates as metadata only (no data files), cached locally like the OpenML upload dates, so the date tiebreak can apply to UCI tables. The Phase 7 result stays as committed; a later rerun with UCI dates is labelled as such.

### D-068: Phase 8 plan, owner's choices (owner, 2026-12-24)
- **Owner module:** the owner hand-writes `datasetdna/crawl/checkpoint.py` (loop 16), the SQLite crawl ledger: runs, per-dataset records, an append-only event log, and per-hub cursors. OWNERSHIP row and deny rule added at the owner's request.
- **First real crawl:** OpenML, `--limit 200`, stopping at 500 MB downloaded in total; raw files deleted right after fingerprinting. Any UCI or PMLB crawl needs its own volume approval.
- **PMLB licence:** a PMLB table is indexed only when its metadata links an OpenML or UCI source whose licence passes `is_publishable`; otherwise it is skipped with a reason.
- **UCI dates:** `year_of_dataset_creation` stored as 1 January of that year and marked year-only. Two tables of the same year tie, so the edge stays undirected.
- **Separate index:** the crawl writes to `data/cache/crawl/`, never to the benchmark or Phase 6 stores. Nothing measured there is used for tuning.

### D-069: Crawl licence rule and one lap per run (assistant, 2026-12-24; owner may object)
- **OpenML licences:** the crawler indexes an OpenML table whatever its licence field says, and stores a `publishable` flag beside its sketch, as Phases 1 and 6 did (D-018). OpenML's generic "Public" is the upload's visibility, not a licence; requiring a publishable licence would skip most of OpenML (129 of 165 benchmark bases say "Public"). Only a public release is limited to publishable tables. UCI keeps its open-licence rule (CC BY 4.0, CC0), and PMLB keeps D-068 (a publishable OpenML source).
- **One lap per run:** a run lists from the ledger's saved cursor to the end, then from the start back to that cursor. A crash or a limit resumes where it stopped, and failed datasets and changed versions earlier in the listing are still found. The ledger's `should_fetch` skips everything already done, so a lap costs listing requests, plus one metadata request per UCI or PMLB dataset (their versions are known only after `resolve`).
- **Failures:** recorded with the error's class name only, never its message, which can quote a cell value.

### D-070: First crawl keeps the 500 MB cap (owner, 2026-12-24)
- The dry run (`--hub openml --limit 200 --max-mb 500`, metadata only) planned 100 tables for 494,042,716 bytes before the budget stopped it. The owner keeps the 500 MB cap and the per-file default of 200 MB, so the first real crawl is expected to stop at the budget, with about 100 tables. `--limit 200` stays as the upper bound.

### D-071: Phase 8 approved, with a privacy recheck (owner, 2026-12-24)
- The owner approved Phase 8 on condition of a recheck that closes the incomplete cell-value scan: re-download a seeded sample of about 20 indexed OpenML tables, about 100 MB in total (beyond the first crawl's 500 MB; approved), rebuild their text cell values in memory, search every crawl file, and delete the downloads at once. Script `eval/privacy_recheck.py`, result `results/phase8_privacy_recheck.json`.
- Addendum (owner, 2026-12-24): after the first recheck failed on false matches and the diagnosis overran the budget by about 109 MB (NEGATIVE_RESULTS), the owner approved one clean rerun of the same seeded sample, about 100 MB more.

### D-072: Phase 9 plan: API and upload mode (owner, 2026-12-24)
- **Two upload paths.** Recommended: `datasetdna fingerprint` sketches on the user's machine and only the sketch is sent (`{"format_version": 1, "sketch": {...}}`). Also: the server accepts a CSV, TSV or Parquet file up to 50 MB, decided by its bytes (pickle, Excel, zip, gzip refused), sketched in a private temp folder that is deleted in the same request; stale folders are cleared at start.
- **Nothing kept.** A lookup reads the index and writes nothing: no sketch, no file, no file name; the log line holds the path used and the candidate count.
- **OpenAPI from Pydantic.** The OpenAPI 3.1 document is built from the response models' JSON Schema, with one route list (`datasetdna/api/openapi.py`) that the app registers from, so the two cannot drift; a plain script-free docs page. Only Flask was added as a dependency.
- Assistant choices within that: the API reads the index into memory and rereads it when the files change; without the frozen model, lookups answer 503 and the rest works; edges are the same whichever way a pair is asked; when the direction is unknown the column mapping shows b as the child and says "assumed".

### D-073: Phase 9 approved (owner, 2026-12-24)
- The owner approved Phase 9 (API and upload mode) on 2026-12-24. Carried forward: a deployment salt, authentication and rate limits are Phase 11 decisions (`docs/API.md`, Known limits and Privacy).

### D-074: Phase 10 plan: web UI (owner, 2026-12-25)
- **Feedback:** stored locally in SQLite (`data/cache/feedback.sqlite`): the pair, what was shown, the click and a time. No account, IP address, cookie or free text. `datasetdna stats` and `GET /api/stats` count the clicks. Never used for training without a new decision.
- **Screenshots for review:** from the Phase 8 crawl index (96 OpenML tables), plus one golden-example lookup. The crawl index has no link below 0.6, so the low-confidence and empty-index screenshots come from the test fixture and are named so.
- **Low confidence:** below 0.6, one UI constant. It changes only how a link looks.
- Assistant choices within that: `GET /api/graph` for the map (one link per pair, the most specific: parent, then sibling, then related; capped at 2,000 tables); Flask serves the built UI; react-router 7 and vitest 5, because the versions first installed had published security advisories (`npm audit` is clean); one `playwright-core` (1.63) shared with axe through an npm override.

### D-075: Phase 10 approved (owner, 2026-12-25)
- The owner approved Phase 10 (web UI) on 2026-12-25 after reviewing the screenshots in `docs/screenshots/`. Carried forward: rewording the Phase 4 evidence sentences (NEGATIVE_RESULTS, Phase 10) and writing `AI_USAGE.md` before any release.

### D-076: Phase 11 plan: hardening, and what `make reproduce` covers (owner, 2026-12-25)
- **Scope:** a coverage run, a CI matrix (Ubuntu, Windows, macOS on Python 3.12), Docker Compose, a privacy and security audit, a performance benchmark, `docs/ARCHITECTURE.md`, `make reproduce` and `make demo`. Exit gate: a fresh clone reproduces all results. No owner loop: every Phase 11 file is an assistant file.
- **The fresh clone:** a clean folder in the assistant's container, with empty caches.
- **Downloads:** the owner first approved the core set at about 1.2 GB. Before any download, the assistant found its UCI figure was the size of the converted cache, not of the CSV downloads (UCI sends no file sizes), and estimated about 2 GB in total. The owner then approved **2.2 GB as a hard stop on real bytes**. Every download in every process adds to one ledger, and a download that would pass the stop is cut off mid-stream (`HttpClient.download`, `DATASETDNA_DOWNLOAD_LEDGER` and `DATASETDNA_DOWNLOAD_BUDGET`).
- **Inputs are pinned, not rebuilt:** the committed registries (`benchmark/base_tables.yaml`, `uci_tables.yaml`, `real_family_tables.yaml`) list each file's sha256. The rebuild downloads those files and refuses any that differ. The registry summaries (`phase1_registry_summary`, `phase6_uci_registry`) record live hub listings, so they are listed as not reproduced.
- **The Phase 8 results are not reproduced:** they are a crawl of what OpenML served that day, and no crawl data is committed. The frozen test split is not scored again; `phase5_test_run --rerun-identical` checks it, as in `make eval`.
- **The comparison:** each tracked file is compared with `git show HEAD:<path>`. JSON results are compared on their `result` part, with fields named for time (`seconds`, `minutes`, `elapsed`, `wall`) left out and counted. Markdown results are compared without their first-line provenance comment. Every other file is compared byte for byte. The run fails if any reproducible file differs or is missing.

### D-077: Phase 11 defaults: deployment, limits, audits and the coverage floor (assistant, under D-076)
- **Salt:** a deployment sets `DATASETDNA_INDEX_SALT`. The committed salt is for local use only. A new salt means rebuilding the index.
- **No accounts; local by default:** `datasetdna serve` binds to 127.0.0.1, and Docker publishes the port on 127.0.0.1. Public use needs a reverse proxy with TLS and authentication (`docs/SECURITY.md`).
- **Rate limit:** at most 10 `POST /api/lookup` calls a minute per client address, in memory (HTTP 429, code `too_many`). `lookups_per_minute=0` turns it off; test fixtures do that.
- **Docker:** waitress (`serve --production`), a non-root user, a read-only root filesystem, every capability dropped, a health check on `/api/health`, and no data in the image. `waitress` is the one new runtime dependency.
- **The server needs no dev-only library:** the bundle path, its pinned hash and the check moved from `eval/phase5_test_run.py` to `datasetdna/bundle.py`. A bundle with a wrong hash now means "no model", not a crash.
- **URLs:** only http and https are opened (urllib would also open `file://`).
- **Audits in CI:** pip-audit and npm audit on every push. CVE-2026-137940 (pillow, dev-only, `ImageMath` unused, no fix released) is accepted, with the reason in `eval/phase11_security_audit.py` and `docs/SECURITY.md`.
- **Coverage floor:** CI fails on Linux below 80%: the total measured without data caches (`results/phase11_coverage.json`, run `no_caches`), rounded down to a whole percent. On Windows and macOS the suite runs without the floor.

### D-078: What the fresh-clone comparison excuses, and how each is proved (assistant, under D-076)
Each is reported in `results/phase11_reproduce.json` under its own status, never as plain `identical`. The owner may object at the Phase 11 review.
- **`identical_apart_from_code_sha`** (Phase 4 validation and golden, Phase 6 cross-hub): the rebuilt bundle with the committed commit stamp swapped back must hash to the committed sha256, and the stamp must occur exactly once. Only the bundle-hash fields may differ.
- **`identical_on_committed_inputs`** (the three Phase 3 results): rerun on a copy of the corpus without `openml:42705`; the full-rebuild differences are listed beside it.
- **`identical_apart_from_later_reporting`** (`phase1_fetch_all`, `benchmark_v2_stats`): only the field ff1baa9 added, and skip reasons whose committed text is the exact start of the rebuilt one.
- **`identical_apart_from_known_edits`** (`phase1_spot_check_v2.md`): the one hand-edited title line.
- **`identical_by_rerun_check`** (`phase5_test.json`): only if the run's log shows `phase5_test_run --rerun-identical` passed. The file is never rewritten (D-049).
- Placeholder files such as `results/.gitkeep` are not results. Logged commands are stored with paths relative to the clone.

### D-079: Phase 11 approved (owner, 2026-12-26)
- The owner approved Phase 11 (hardening) on 2026-12-26: the fresh clone reproduces every rebuildable result (`results/phase11_reproduce.json`, D-078), and CI is green on Ubuntu, Windows and macOS.
- Open: whether to update the committed Phase 3 numbers to the full corpus with `openml:42705` (which would also update D-038 and the docs that quote them). Until the owner decides, the committed numbers stay as they are. Also open: the two ruff findings in owner files (`table_sketch.py:183`, `train.py:352`), the owner's call.

### D-080: The committed Phase 3 numbers stay unchanged (owner, 2026-12-26)
- The owner decided to keep the committed Phase 3 results (recall, transform detection, diagnostics), computed without `openml:42705`. They match a rerun on those inputs (`identical_on_committed_inputs`, D-078); the full-rebuild differences stay listed in `results/phase11_reproduce.json` and NEGATIVE_RESULTS. D-038 and the docs are unchanged. Closes the first open item of D-079.

### D-081: Phase 12 plan: write-up and release (owner, 2026-12-26)
- **Exit gate check:** `eval/trace_numbers.py` and its test. Every measured number in `README.md`, `docs/WRITEUP.md` and `docs/CLAIMS.md` sits in a row or paragraph that links a `results/` file, and equals a value in that file as printed.
- **Release package:** frozen manifests, table digests, registries (IDs, source URLs, licences, sha256) and sketches. Sketches only for open-licence tables (OpenML "Public", CC0, CC BY, credited); the tables marked GPL-1, GPL (>= 2), non-commercial or NA appear by ID and sha256 only. No raw files, cell values or crawl index. Built into a gitignored folder and attached to the GitHub release by the owner; its checksums are committed.
- **v1.0** is tagged on a new `main` branch made from the final Phase 12 commit, after the owner approves the phase. The owner makes `main` the default branch and publishes the release.
- **Write-up:** `docs/WRITEUP.md`, a 4–6 page paper draft by the assistant from committed results, marked as a draft for the owner to rewrite.
- **`AI_USAGE.md`** is generated by `eval/ai_usage.py` from `docs/OWNERSHIP.md` and git history; a test regenerates it and checks OWNER files' blame authors.
- Open: the code licence (no LICENSE file yet), the owner's choice.

### D-082: The release package includes OpenML "Public" tables (owner, 2026-12-26; overrides D-018 for the release only)
- The assistant first counted OpenML's "Public" as an open licence in the Phase 12 plan question, then found D-018, which says "Public" is the upload's visibility, not a licence, and keeps such tables out of a public release. Asked again with that correction, the owner chose to override D-018 for the v1.0 release package.
- **In the package's sketches:** tables whose licence passes `is_publishable` (CC0, public domain, CC BY, D-018) and tables whose OpenML licence field reads "Public". The package README says the "Public" label is OpenML's upload visibility, not a licence grant, and lists those tables apart.
- **Still out:** GPL-1, GPL (>= 2), non-commercial terms, NA and anything else unrecognized. They appear by ID, source URL and sha256 only.
- D-018 stays in force everywhere else: the `publishable` flags in the registries and the crawl index are unchanged.

### D-083: What the AI_USAGE test checks (assistant, under D-081)
- The plan said the test regenerates `AI_USAGE.md` and fails on any difference. Repository-wide line counts change with every commit, so that test would fail after any later change. The test therefore checks the header and the owner-module table exactly (they change only when an OWNER file changes), plus that no OWNER-file line is by Claude Code in git blame. The repository totals are a snapshot labelled with its commit, regenerated by `make ai-usage` before a release.
- The number tracer matches a printed number against every value in the linked file, so a number can pass by coincidence. The README, CLAIMS and WRITEUP numbers were also checked by hand against the exact fields; sums not stored in any result were removed.

### D-084: Phase 12 approved; v1.0 (owner, 2026-12-26)
- The owner approved Phase 12 (write-up and release) on 2026-12-26: `make trace` reports no untraced number, and CI is green on all jobs. `main` is created from the final Phase 12 commit. The session could not push the `v1.0` tag (the connection was cut on every try while branch pushes worked), so the owner creates and pushes it.
- Still open, the owner's to do: review `docs/CLAIMS.md` row by row (it stays marked as a draft until then), rewrite `docs/WRITEUP.md` in their own words, choose a code licence (no LICENSE file yet), make `main` the default branch and publish the GitHub release with the package attached.

### D-085: Code licence, MIT (owner's choice delegated, 2026-12-26)
- The owner asked for the licence that suits the project best. MIT: the shortest common permissive licence, widely understood by employers and reviewers, compatible with the project's dependencies (BSD, MIT, Apache-2.0), and the code holds no patentable invention that would call for Apache-2.0's patent grant. Copyright holder: the owner.
- It covers the code only. Base tables and their sketches keep their source licences (D-018, D-082). The `v1.0` tag predates the file; the licence applies from this commit on `main`.

### D-086: A read-only live demo on GitHub Pages (owner approved the plan, 2026-12-26)
- **What:** a static build of the UI (`VITE_DEMO=1`) reads files exported by `eval/export_demo.py` instead of a server. It is deployed to GitHub Pages by `.github/workflows/pages.yml` on every push to `main`, after the unit tests and a Playwright click-through with axe checks.
- **Why static:** a public server would accept strangers' uploads. The demo has no server: uploads and feedback are off and say so, and nothing is stored.
- **The files:** the real Flask app answers every GET endpoint over the crawl index through its test client, so each file is the API's own output. Each is validated against its response schema (unknown keys fail), tables whose licence the release leaves out are refused (D-082), and the total is capped at 2 MB. They hold hub metadata, column names, aggregate statistics and verdicts, never sketches or cell values. They are committed in `web/demo-public/demo-data/` because CI has no crawl index; this is API output like `results/`, not raw data. A normal build ships none of them.
- **Routing:** Pages has no fallback for app routes, so the demo uses hash links (`/#/dataset/openml:49`). The normal build is unchanged.
- **Refreshing:** after a new crawl, run `make demo-data`, check and commit.

### D-087: The owner's write-up; no claims ledger in the repository (owner, 2026-12-26)
- `docs/WRITEUP.md` is now the owner's own text, committed with the owner as author. Claude Code only converted it to Markdown: headings, bullet lists, the two tables, links on the result paths, and code marks around the direction formula. One sentence changed, at the owner's review: "It was reimplemented straight from the paper", because the SimClone baseline code is by Claude Code (`AI_USAGE.md`).
- `docs/CLAIMS.md` is removed at the owner's decision. The number check (`make trace`) now covers `README.md` and `docs/WRITEUP.md`, and also accepts written dates such as "26 Dec 2026".

### D-088: AI_USAGE.md is written by hand (owner, 2026-12-26)
- At the owner's request, the generator `eval/ai_usage.py`, its test and the `make ai-usage` target are removed. The owner writes `AI_USAGE.md` by hand. It must still state the real split (`CLAUDE.md`); `docs/OWNERSHIP.md` and git history remain the record it can be checked against. This replaces the generated part of D-081 and D-083.

### D-089: Working files removed from the repository (owner, 2026-12-26)
- At the owner's request, `AI_USAGE.md`, `CLAUDE.md`, `.claude/settings.json`, `docs/MASTER_PROMPT.md` and `docs/OWNERSHIP.md` are removed from the repository; the owner is writing replacements. Earlier versions stay in git history.
- So nothing breaks: the security audit keeps its own copy of the 19 owner files (`OWNER_FILES` in `eval/phase11_security_audit.py`) and uses `docs/OWNERSHIP.md` only when it exists; `tests/unit/test_ownership_guardrails.py`, which only checked that OWNERSHIP and `.claude/settings.json` agree, is removed. Links to these files in other docs stay broken until the replacements land.
