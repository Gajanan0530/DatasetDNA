# Progress

Newest entry first. Each phase entry follows the phase report template in `docs/MASTER_PROMPT.md`.

## Phase 8: crawler (started 2026-12-24), branch `Caesar/phase-8-crawler`

**Plan approved (2026-12-24):** D-068. OpenML, UCI and PMLB adapters; size and licence filters; a resumable, incremental crawl with a dry run, a byte budget and stats; graph updates; a privacy audit. One owner loop: `crawl/checkpoint.py` (16). First real crawl: OpenML, 200 tables, 500 MB cap.

**Done so far:**
- Loop 16 (`crawl/checkpoint.py`): OWNERSHIP row and deny rule, brief `docs/briefs/checkpoint.md`, contract `docs/contracts/checkpoint.md` (v1.0), 22 unit tests and 1 property test (skipped until the file exists). Checked against a throwaway reference outside the repo (all 23 pass) and four broken versions (cursor saved outside the transaction, skipped datasets refetched, bytes summed from records, no resume): each caught. The reference was deleted.
- Crawler (assistant): `crawl/adapters.py` (protocol and shared types), `crawl/hubs.py` (OpenML, UCI, PMLB), `crawl/filters.py` (size and file-size rules with reason codes), `crawl/crawler.py` (the loop: dry run, limit, byte budget, resume, one lap per run, delete-raw in `finally`, graph rebuild), `crawl/audit.py` (cell-value scan of every written file, leftover raw files, metadata keys), `datasetdna crawl` and `datasetdna stats` in `cli.py`. UCI metadata now keeps the creation year and last-updated text. D-069: OpenML is indexed whatever its licence field (flagged `publishable`, as in D-018); one lap per run.
- Tests: 20 adapter and filter tests on recorded hub responses (`tests/fixtures/crawl/`), 11 crawl tests on a fake hub with an in-memory test ledger (index and graph, privacy scan, dry run, budget, limit and resume, failure by class name, size skips, crash and resume, changed versions), 5 CLI tests, and 1 crawl test on the owner's real ledger (skipped until it exists). Full suite: 1,498 passed, 3 skipped (owner ledger tests), 1 failed (golden C in Phase 4, D-048), 1 xfailed.
- Privacy audit `eval/privacy_audit.py` (cell-value scan, raw files, metadata keys, ledger reasons; writes `results/phase8_privacy_audit.json`), 6 tests. `docs/CRAWL.md`: how to run, budget, politeness, resume, and the scheduled run as a documented cron recipe (not switched on).
- **Dry run, OpenML, `--limit 200 --max-mb 500` (2026-12-24, metadata requests only, nothing written):** 104 listed, 3 skipped as too small, 100 planned for 494,042,716 bytes (1 of unknown size), then stopped by the 500 MB budget. So the approved cap allows about 100 tables, not 200. Not a committed result: the real crawl's summary will be.
- **Loop 16 implementation:** written by the owner (c68bbf6). Strict owner tests 24 of 24 pass on Linux (including the crawl test on the real ledger); format check and mypy clean.
- **Loop 16 review, round 1 (2026-12-24):** correct against the contract; one CI blocker. Findings:
  1. Lint (blocks CI): `ruff check` reports UP017 twice: use `datetime.UTC` instead of `timezone.utc` (lines 54 and 92). CI is red on c68bbf6 for this alone.
  2. Naive clocks: the contract says the clock returns an aware datetime, but a naive one is accepted and `astimezone` reads it as the machine's local time. On a UTC machine that is harmless; in India, a naive 12:00 would be stored as 06:30 UTC, silently. Raise `ValueError` when `tzinfo` is None.
  3. Nit: `assert cur.lastrowid is not None` disappears under `python -O`; `GraphStore.save_graph` raises `RuntimeError` instead.
  4. Note, no change needed: every check runs before the transaction, and the three writes share one `with self._con:` block, so the atomic test holds by construction. `should_fetch` reads exactly like the rule.
- **Loop 16 review, round 2:** all three findings fixed by the owner (ac06fd7): `datetime.UTC`, naive clocks raise `ValueError`, `RuntimeError` replaces the assert. Strict tests 24 of 24, ruff, format and mypy clean, CI green. Contract v1.1 records the naive-clock rule; test `test_a_naive_clock_is_refused` added. Explain check sent.
- **Loop 16 explain check: passed (3 of 3).** One transaction keeps the cursor from getting ahead of an unrecorded dataset; `skipped` is a decision, so retrying repeats it, while `failed` may not recur; events keep every attempt's bytes, while the datasets row keeps only the latest. Loop 16 closed.
- **First real crawl, OpenML (2026-12-24), `--limit 200 --max-mb 500`:** one run, killed once by the job's two-hour limit and resumed (same run, same budget). It stopped at the budget after 494,042,716 bytes: 96 tables indexed, 3 skipped (too few rows), 4 failed (`ArrowInvalid`). All 96 carry OpenML's "Public" field, so none is publishable (D-069). Graph: 214 pairs scored, 5 parent links and 6 sibling links, 7 families of 2 or more. Results: `phase8_crawl_openml.json` (the resumed process and the run's bytes), `phase8_index_openml.json` (ledger totals and graph), `phase8_crawl_related_pairs.json` (every linked pair by name).
- **Privacy audit: pass** (`phase8_privacy_audit.json`): no raw file left, only expected metadata keys, ledger reasons are codes or class names, no cell value found in any written file. The value scan covered only the resumed process's table (1 of 96), because the killed process's values were never written down; reported as `value_scan_complete: false`.
- Fixes found by the real run: a hard kill skips `finally`, so one raw file was left until deleted by hand; every run now first removes stale temp folders. The crawl summary now carries the ledger's counts; `stats --result` writes the totals; the audit reports value-scan coverage. Weak spots logged in NEGATIVE_RESULTS (generated tables point the wrong way, one false friend).
- **Privacy recheck (D-071):** first run failed on false matches (category words inside other tables' column names; no leak) and the diagnosis overran the download budget by about 109 MB (NEGATIVE_RESULTS). The audit now sets aside values found inside stored names. **Clean rerun: pass** (`phase8_privacy_recheck.json`): 16 tables re-downloaded (99,996,822 bytes), 427 values searched in 5 files, 0 hits, 3 values explained by names, 0 raw files left. Every re-downloaded file matched the ledger's sha256.
- **Phase 8 approved by the owner (2026-12-24, D-071), closed with the clean recheck.**

## Phase 7: graph builder (started 2026-12-24, approved 2026-12-24), branch `Caesar/phase-7-graph`

**Plan approved (2026-12-24):** D-062. The golden gate runs on A, B, D and E; upload dates break direction ties; the graph is a DAG. Two owner loops: `graph/builder.py` (14) and `graph/families.py` (15).

**Phase report (2026-12-24)**
- **Goal:** turn the model's pair verdicts into a lineage graph: families, roots, siblings, transitive reduction, confidence along paths, storage, and a frozen graph JSON schema.
- **Built by the owner (two OWNER loops):** `datasetdna/graph/builder.py` (loop 14: kept edges, direction from the model or upload dates, cycle breaking, transitive reduction, ancestor links) and `datasetdna/graph/families.py` (loop 15: families, roots, clear roots, siblings).
- **Built by the assistant:** `graph/schema.py` and `docs/schemas/graph-v1.json` (schema v1), `graph/pipeline.py`, `graph/storage.py`, `eval/phase7_graph_real_families.py`, the Phase 7 step in `eval/reproduce_eval.py`, both briefs and contracts, and the tests: 35 + 5 for the builder, 19 + 5 for families, the golden Phase 7 test, schema, storage and report tests.
- **Tests (Linux):** full suite 1,462 passed, 1 failed (golden false friend C in Phase 4, the known limit in D-048, skipped on CI), 1 strict xfail (C in the Phase 7 gate). Owner strict tests: builder 40 of 40 (also run by the owner on Windows), families 24 of 24. ruff check, format check and mypy clean on 166 source files. `make eval` reproduced all 7 result files (1 of them Phase 7), the test run and every figure.
- **Results:**
  - Golden gate: A is the root, B and D its children and siblings by common parent, E alone. With C included it fails (strict xfail, D-048).
  - Real-family graph (`results/phase7_graph_real_families.json`, details below): 7 of 25 documented families whole, 18 split. Of 20 documented steps, the upload-date tiebreak raises right-way arrows or paths from 4 to 12, with 0 reversed in either mode; 7 stay missing.
  - Builder speed on sparse graphs after the review: 0.112 s for 10,000 tables (timed in chat on Linux; not a committed result).
- **Decisions:** D-062 (gate, dates, DAG), D-063 (schema v1), D-064 (builder choices), D-065 (families choices), D-066 (schema enforces sorted pairs).
- **Negative results (`docs/NEGATIVE_RESULTS.md`):** most documented families come out split, inherited from the Phase 6 low-cardinality weakness; the two heart families merge.
- **Ownership:** both OWNER modules written by the owner; reviews closed after 2 rounds each; explain checks passed 3 of 3 each.
- **Open questions for the owner:** (1) The graph merges the Cleveland and Hungarian heart families, which the list keeps split. Keep the list as it is and log this as a known merge, or join them in a new list version? (2) UCI tables have no upload date here, so the tiebreak never applies to them. Fetch UCI donation dates in Phase 8 (metadata only), or leave it?
- **Exit gate (golden example gives A as root, B and D as children, B and D as siblings): pass.**
- **Approved by the owner (2026-12-24), D-067.** Heart families stay split in the list (known merge); Phase 8 fetches UCI donation dates (metadata only). Waiting for "start phase 8".

**Done so far:**
- Graph schema v1 (D-063): `datasetdna/graph/schema.py`, `docs/schemas/graph-v1.json`, 5 tests.
- Loop 14 (`graph/builder.py`): brief `docs/briefs/builder.md`, contract `docs/contracts/builder.md` (v1.0 draft), 35 unit tests and 5 property tests (skipped until the file exists). The assistant checked the tests against a throwaway reference outside the repo (all 40 pass) and against four broken versions (each caught), then deleted it.
- Contract v1.0 after the owner kept choices A and B (D-064). The owner is implementing.
- Loop 15 (`graph/families.py`): brief `docs/briefs/families.md`, contract `docs/contracts/families.md` (v1.0 draft), 19 unit tests and 5 property tests. Checked the same way: all 24 pass on a throwaway reference; 3 of 4 broken versions are caught, and the fourth turned out to be logically the same as the rule, so the contract now states the simpler rule ("a clear root is exactly one root").
- Assistant files: `graph/pipeline.py` (sketches → candidates → features → `Edge`s), `graph/storage.py` (SQLite verdicts and versioned graphs, JSON export), 8 tests.
- Contract v1.0 for families after the owner kept choices A and B (D-065).
- Real-family graph report `eval/phase7_graph_real_families.py` (runs once both owner modules exist): builds the graph from the Phase 6 verdicts of retrieved pairs, with and without the upload-date tiebreak, and compares it with `benchmark/real_families.yaml`. 5 tests on hand-built graphs. OpenML upload dates fetched for all 227 OpenML tables (metadata only, cached locally); the 19 UCI tables have none.
- **Loop 14 implementation:** written by the owner (95365bf). Strict owner tests 40 of 40 pass on Windows and Linux; ruff check, format and mypy clean.
- **Loop 14 review, round 1 (2026-12-24):** correct against the contract; no blocker. Findings:
  1. Speed (should fix before Phase 8): `_ancestor_links` walks every later node in topological order for every table, linked to it or not. Time grows with the square of the table count: 0.06 s for 1,000 tables, 0.24 s for 2,000, 0.9 s for 4,000 (sparse chains, measured on Linux). By that trend, 10,000 tables takes about 6 s and 100,000 about 10 minutes, though most tables have no descendants at all. Idea: only visit the tables reachable from `u`.
  2. Typing: `_ArrowInfo = dict[str, Any]` hides the field types from mypy. A misspelled key, or a confidence that isn't a float, would only fail at run time inside `ParentLink(**...)`. A `TypedDict` (or a small frozen dataclass) lets mypy check it.
  3. Repetition: in `_classify`, the "upload_dates" and "model" branches build the same dict, apart from `direction_source`. Setting the source in each branch and building the arrow once removes the duplicate and the extra `continue`.
  4. Message: the unknown-table error names both ids even when only one is missing. Naming the missing one(s) helps whoever calls it.
  5. Note, no change needed: the best-path search keeps one best path per node, and breaks ties as it goes. That matches the contract, because extending tied paths by the same arrows keeps their order. Good use of the topological order.
- **Loop 14 review, round 2 (2026-12-24): closed.** The owner fixed all four (ad73135). The arrow is now a frozen dataclass typed with `DirectionSource` and `Label`; it is built once per edge; the error names only the missing ids; ancestor links visit only reachable tables. Timing on the same sparse graphs: 0.009 s for 1,000 tables, 0.028 s for 2,000, 0.031 s for 4,000, 0.112 s for 10,000 (was 0.06, 0.24 and 0.9 s for the first three). Strict owner tests 40 of 40; ruff, format and mypy clean. Explain check next.
- **Loop 14 explain check (2026-12-24): passed, 3 of 3.** The owner explained, in their own words: why transitive reduction keeps reachability and where A→C's information goes (a `DroppedLink` and an `AncestorLink` from the path); why the weakest arrow goes first and why ties must not depend on input order (the order-free guarantee); and why path confidence is a product, what it assumes (independent links), and why it can't exceed either arrow. One nuance added in chat: the two links share the middle table, so they are not truly independent; the product is a simple, conservative model, not an exact probability. **Loop 14 closed.**
- **Loop 15 implementation:** written by the owner (d49d8bf). Strict owner tests 24 of 24 pass on Linux; ruff check, format and mypy clean.
- **Loop 15 review, round 1 (2026-12-24):** correct against the contract; no blocker. Findings:
  1. Ordered pairs: the sibling step looks up a SIBLING link as `(u.a, u.b)` and trusts `a < b`. A hand-built `Dag` with the link as `("y", "x")` and a common parent gave the same pair twice, once each way. `build_dag` always sorts, so real runs were not affected. Fixed on my side: `schema.py` now enforces `a < b` for `UndirectedLink` and `SiblingPair` (D-066), so such a `Dag` can't be built. No owner change needed.
  2. Dead code: `parent_graph` is built and passed to `_siblings`, which never uses it.
  3. Nit: `roots` is sorted again, though it is drawn from the already-sorted members.
  4. Note, no change needed: "common parent wins" is done by skipping any SIBLING link whose pair is already in `best`. Clear and correct.
- **Loop 15 review, round 2 (2026-12-24): closed.** The owner fixed findings 2 and 3 (097df1d): the unused parent graph is gone, and roots are no longer sorted twice. Strict owner tests plus the golden gate: 29 passed, 1 xfailed; ruff, format and mypy clean. The real-family report reruns identical. Explain check next.
- **Loop 15 explain check (2026-12-24): passed, 3 of 3.** See the explain-check log. **Loop 15 closed.**
- **Golden Phase 7 gate passes** with both owner modules: 5 passed, 1 strict xfail (C, D-048).
- **Real-family graph** (`results/phase7_graph_real_families.json`, description only, frozen model, no tuning). 246 tables, 1,537 of the 1,644 Phase 6 verdicts (the retrieved pairs). 25 documented families: 7 come out whole, 18 are split. 20 documented parent-to-child steps:
  - model direction only: 4 arrows the right way, 9 undirected, 7 missing, 0 reversed;
  - with the upload-date tiebreak: 8 arrows the right way, 4 right-way paths, 1 undirected, 7 missing, 0 reversed. 28 of the 50 kept arrows got their direction from dates.
  - Rerun gives an identical result; `make eval` now covers it.
- Golden Phase 7 test `tests/golden/test_golden_phase7.py`: the gate on A, B, D and E; the graph export holds no cell value or row tuple; with C included it is a strict xfail (D-048). Against the throwaway references: 4 passed, 1 xfailed. The C case fails because the model calls A–C PARENT_OF with no direction, and the upload dates then make A the parent of C.

## Phase 6: real-family validation (started 2026-12-23), branch `Caesar/phase-6-real-families`

**Plan approved (2026-12-23):** D-055. A real-family list from issue 167 and OpenML and UCI sources; a pipeline run with the frozen model; a UCI-trained model for the cross-hub test; 30 edges hand-checked by the owner.

**Phase report (2026-12-23)**
- **Goal:** test the frozen pipeline on real, documented dataset families, run the cross-hub test, and have the owner hand-check the top edges.
- **Built (all by the assistant; no OWNER module this phase):** `benchmark/real_families.yaml` and `real_families.py`, `datasetdna/collectors/uci.py`, `benchmark/build_uci_registry.py` with `benchmark/uci_tables.yaml`, `eval/phase6_sketch.py`, `eval/phase6_real_families.py`, `eval/phase6_hand_check.py`, `eval/phase6_cross_hub.py`, Phase 6 steps in `eval/reproduce_eval.py`, `docs/HAND_CHECK.md`, the v3-uci manifests, and tests for each. The owner's modules (LSH, pair features, train, calibrate, metrics) ran unchanged.
- **Tests (Linux):** full suite 1,372 passed, 1 failed (golden false friend C, the known limit in D-048); ruff check, format check and mypy clean; `make eval` reproduced all 6 result files (3 of them Phase 6), the test run and every figure, in 3.5 minutes.
- **Results:**
  - Real families with the frozen model (`results/phase6_real_families.json`): found (in the top 10 and called related) 0.5632 [0.3972, 0.7466] on the 7 families with no member in the benchmark (87 pairs); 0.5 [0.08, 0.7741] on 15 train/val families; 0.6667 [0.6186, 1.0] on 3 test families. Direction right on 9 of 10 decided documented steps, abstain 0.5. Documented label named in 1 of 15.
  - Hand check (`results/phase6_hand_check.json`): precision@30 0.3333 [0.1923, 0.5122], 10 related of 30, none unsure.
  - Cross-hub (`results/phase6_cross_hub.json`): the UCI-trained model (1,665 pairs, 111 bases) gets related F1 0.9892 on its own UCI test split. On the real OpenML families it finds 0.5747 of the headline pairs (frozen: 0.5632), direction 0.625 on 8 decided steps (frozen: 0.9 on 10), and calls 11 of the 20 rejected edges related (frozen: 14).
  - Registry (`results/phase6_uci_registry.json`): 130 of 210 UCI tables used, every refusal with a reason; benchmark v3-uci 1,950 pairs (`results/benchmark_v3-uci_stats.json`).
- **Decisions:** D-055 (owner's choices), D-056 (family rules and leakage groups), D-057 (UCI registry, no-overlap rule, how the index sketches tables), D-058 (hand-check protocol), D-059 (hand check done; 43063 and heart_statlog kept; families not changed after seeing results, which the owner confirmed).
- **Negative results (`docs/NEGATIVE_RESULTS.md`):** tables of low-cardinality columns cannot be found by search; the model leans on column names; documented changes are rarely named; training on UCI changes little; shared schemas (NASA defect sets, ChaLearn tasks) fool the model. Also: my first family draft missed four members, two OpenML bases are truncated, and a log-key clash miscounted the first UCI build (all fixed).
- **Ownership:** no OWNER file was written or changed. The owner reviewed the family list (two entries) and wrote all 30 hand-check verdicts. No explain check is due (no new OWNER module).
- **Open questions for the owner:** (1) Low-cardinality columns: should a later phase add a privacy-safe way to index them (a design change to your canonical and LSH modules)? (2) Should the benchmark recipes add column renames and target changes, which real re-uploads have and the model misses?
- **Exit gate (results plus limitations): pass.** Results are committed above with their files; limits are in the model cards and `docs/NEGATIVE_RESULTS.md`. Human checkpoint passed: the owner hand-checked 30 top edges. Waiting for "approved, start phase 7".

## Phase 5: evaluation harness and baselines (started 2026-12-23), branch `Caesar/phase-5-eval`

**Plan approved (2026-12-23):** D-049. Loop 13 (`eval/metrics.py`), SimClone, the single guarded test run, figures, error analysis, `make eval`.

**Module loop 13: `eval/metrics.py` (OWNER)**
- Brief: `docs/briefs/metrics.md`. The owner chose the base-level bootstrap, `None` when undefined, and skipping undefined redraws (D-050).
- Contract v1.0: `docs/contracts/metrics.md`. Tests: `tests/unit/test_metrics.py` and `tests/property/test_metrics_props.py` (48 test cases).
- The tests were checked against a throwaway implementation, then deleted (D-026). The first run missed 2 of 21 planted bugs: a missing shape check (a length-1 array broadcasts silently) and groups taken in first-seen order instead of sorted order (the test groups happened to be sorted). Tests for both were added; then 21 of 21 were caught.
- Implementation: written by owner (85dc950). Strict owner tests 48 of 48 pass, also with warnings turned into errors; full strict suite 1,255 passed (golden C deselected, D-048); ruff check, format check and mypy clean; CI green.
- Review round 1 (2026-12-23): 2 findings, both small; no correctness bugs. The bootstrap follows section 7 step by step (sorted groups, one generator, whole groups concatenated in pick order), F1 uses the `2·tp` form, and undefined scores are `None` everywhere.
  1. Small risk: `_check_binary_1d` casts any array to float before checking. So text such as `["1", "0"]` is accepted, and complex values are accepted with the imaginary part dropped (`1j` is read as 0, with only a warning). The contract allows only 0/1 or `True`/`False`. Suggest checking the array's kind (bool, integer or float) before the cast.
  2. Small risk: `n_boot` given as a NumPy integer (`np.int64(1000)`, for example from a config or an array) is refused. This is the same situation as loop 11's bin count (214b0ef). Suggest accepting NumPy integers too, still refusing `bool`.
- Fix: 7e69451 (merged in 831e7e8). Both findings closed: text, complex and object arrays raise `ValueError`; `np.int64` is accepted for `n_boot` and `bool` is still refused. Strict tests 48 of 48 pass, also with warnings as errors; ruff check, format check and mypy clean.
- Review round 2 (2026-12-23): 1 finding, small.
  1. Small risk: a NumPy `n_boot` is stored as given, so `BootstrapCI.n_boot` can be `np.int64`. The contract types the field as `int`, and `json.dumps` refuses `np.int64` ("Object of type int64 is not JSON serializable"), so writing a result file would fail. Suggest storing `int(n_boot)`.
- Fix: 05f68b1. `n_boot` is stored as `int(n_boot)`; a result built with `np.int64(5)` serializes to JSON. Strict tests 48 of 48 pass, also with warnings as errors; ruff check, format check and mypy clean. Review closed after round 3 (0 findings).
- Status: **loop closed on 2026-12-23.** Explain check: pass.

**Test corpus (assistant):** `eval/phase5_test_corpus.py` checks the frozen manifest hash, then sketches the 24 test bases into a separate store and builds the 360 test feature rows. No label is read and nothing is scored.
- First run: 21 test pairs could not be sketched. Every failure was `number_text requires a finite number, got nan`. Cause: a column held a subnormal value (not zero, smaller than about 2.2e-308), `anchor_value` asked `round_to_step` for a step near 1e-310, and `np.round(..., 310)` overflowed to NaN. Train+val never hit this (Phase 3: 0 failures).
- The owner chose to fix it. Contract `docs/contracts/hashing.md` v1.2 and failing tests (0827a97, 36 failing); the tests were checked against a throwaway fix, then deleted (D-026). Fix written by owner (b4dfd5b, 3017501): `np.round` only when `decimals <= sys.float_info.max_10_exp`, otherwise the plain product. Strict tests 202 of 202 pass (4 files, warnings as errors); a sweep of 1,032 tiny-step cases is clean; CI green on 3017501. Review: 2 small findings in round 1 (an unused `noqa` that failed lint, a docstring pointing at a missing file), both fixed. Explain check: pass. D-052.
- Second run: all 360 test pairs sketched, 0 failures; feature rows built.

**SimClone baseline (assistant):** `eval/baselines/simclone.py` reimplements SimClone (arXiv 2407.12802) from the paper: 14 pooled similarity features and a random forest. Six deviations, in D-051. `eval/phase5_simclone.py` scores it with the same grouped folds as `models/train.py` (checked identical). Result: `results/phase5_simclone_cv.json` (written clean at 819c944): related F1 0.959, AUC 0.9479, ECE 0.0307, false friends predicted related 0.6115, 0 feature failures on 2,085 pairs. Tests: `tests/unit/test_simclone.py` (13).

**Test run script (assistant):** `eval/phase5_test_run.py` with 9 guard tests (`tests/unit/test_phase5_test_run.py`).

**Single frozen test run (2026-12-23, after the owner said "go"):** `results/phase5_test.json` (2830704, written clean at f8fdf5e). 360 pairs, 24 bases, 0 unsketched. Values with base-level 95% intervals:
- related: F1 0.9948 [0.9896, 0.9983], AUC 0.9974 [0.9905, 1.0], ECE 0.0098 [0.0042, 0.0198];
- direction: accuracy 0.9278 [0.8872, 0.9637] on 194 decided pairs, abstain 0.1917 [0.1417, 0.2375]; all 7 shuffle-only copies abstained;
- false friends predicted related: 0.0833 [0.0, 0.2083] (24 pairs);
- all six D-038 aims met;
- edge type accuracy 0.8944; 28 of 48 SIBLING pairs were called PARENT_OF;
- labels macro F1 0.6886; TARGET_CHANGE recall 0.0, RECODE recall 0.4595;
- baselines (related F1, AUC): SimClone 0.9612, 0.9585 (false friends related 0.75); value overlap 0.9628, 0.928; column names 0.9568, 0.7843; always related F1 0.8889; bigger-is-parent direction accuracy 0.7716 with abstain 0.325.
- Guard checked: a second plain run is refused; `--rerun-identical` reproduces the file exactly.

**Error analysis (assistant):** `eval/phase5_errors.py` reads the test run's saved predictions (no re-scoring; it first checks they give the committed F1) and writes `results/phase5_error_analysis.json` and `docs/FAILURE_GALLERY.md` (22346ea code, 08924df result). Totals: 3 related-or-not mistakes, 38 edge-type mistakes, 14 wrong directions, 46 undecided parent pairs. The 2 most confident false positives are false friends; most sibling mistakes are siblings called parent-child. Tests: `tests/unit/test_phase5_errors.py` (4).

**Figures (assistant):** `eval/phase5_figures.py`, drawn from committed JSON only: `results/figures/reliability.png`, `edge_confusion.png`, `label_f1.png`, `baselines_auc.png`, `ablations.png` (deb7b8e). Byte-identical on a second run. New dev dependency: `matplotlib`. Tests: `tests/unit/test_phase5_figures.py` (2).

**Phase 4 validation on the owner's metrics:** `eval/phase4_validation.py` now uses `eval/metrics.py` for precision, recall, F1 and fold spread. Rerun: the result equals the committed `results/phase4_validation.json` in every field (provenance aside), and the frozen bundle's SHA-256 is unchanged. A rerun no longer overwrites the bundle; it checks that the retrained model predicts exactly what the frozen one does (D-053).

**`make eval` (assistant):** `eval/reproduce_eval.py` reruns Phase 4 validation, the SimClone CV, the test-run re-check, the error analysis and the figures into a scratch folder, and compares each with the committed file. Result on this machine: "reproduced: 3 result files, the test run and every figure". `make eval-write` rewrites them. Needs the local caches; rebuilding from nothing is `make reproduce` (Phase 11).

**Checks (Linux, 2026-12-23):** full suite 1,320 passed, 1 failed (golden false friend C, the known limit in D-048); ruff check, format check and mypy clean (141 source files); `make eval` reproduced every result and figure. The owner's Windows run is still to do.

**Owner's Windows run (2026-12-23):** full suite 1,314 passed, 7 skipped (the golden Phase 4 tests skip there, since that machine has no frozen bundle). `eval.reproduce_eval` stopped on Windows with "2085 pairs have no cached features": the data steps need the local caches, which only this machine has. Fixes:
- `make eval` now lists the missing caches and then checks what needs no data: it redraws the figures from the committed JSON and compares them byte for byte;
- the figures were drawn in a font only this machine had (Inter), so the bytes would differ by OS. They now use DejaVu Sans, which ships with matplotlib, and were redrawn. Both modes pass here ("reproduced: every figure" with an empty cache; "reproduced: 3 result files, the test run and every figure" with the caches).

**Phase 5 approved by the owner on 2026-12-23** (D-054).

## Phase 4: features and models (started 2026-12-22, approved 2026-12-23), branch `Caesar/phase-4-models`

**Plan approved (2026-12-22):** D-039. XGBoost, ECE and Brier in `calibrate.py`, W&B offline.

**Assistant work (2026-12-23)**
- **Feature harness** `eval/phase4_features.py`: the owner's 51 features for all 2,085 train+val pairs, from the Phase 3 store. It aligns each pair both ways, computes `pair_features`, keeps a resumable cache in gitignored `data/cache/`, and checks the feature-list hash. Summary: `results/phase4_features.json`.
  - 139 groups;
  - the rows group is missing for 0.6451 of values (no comparable rows; loop 8 v1.1);
  - median 0.0188 s per pair, p95 10.2969 s.
  - Grouping is by the base of table A (D-045).
- **Baselines** `eval/baselines/trivial.py` (D-047): column-name match, shape match, value overlap and "bigger table is the parent". Each cut-off is tuned on the training folds only.
- **Validation** `eval/phase4_validation.py`: `results/phase4_validation.json`, written from a clean tree (SHA c6ce2a5) and rerun with identical numbers.
  - **All six D-038 aims are met:**
    - related F1 0.9922, AUC 0.997, ECE 0.0061;
    - direction accuracy 0.886 with abstain 0.1986 (threshold 0.63);
    - false friends predicted related 0.1223.
  - **Also reported:**
    - per-label scores;
    - edge-type confusion;
    - direction confidence calibration (ECE 0.023);
    - shuffle-only exact copies (55, all abstain);
    - fold spreads;
    - five feature-group ablations;
    - the baselines, plus "always related" for scale.
  - The frozen bundle sits in gitignored `data/cache/models/`; its SHA-256 is recorded in the result file.
- **Offline W&B** `eval/tracking.py` (D-047). The validation run logs its summary to `data/cache/wandb/`. A test blocks every non-local socket.
- **Evidence text** `datasetdna/models/evidence.py` (D-046): TreeSHAP from XGBoost, both orders combined, the top reasons in plain words with aggregate values only. A privacy test scans evidence built from the golden tables for row tuples and cell strings.
- **Golden test** `tests/golden/test_golden_phase4.py`, plus `results/phase4_golden.json`:
  - A→B and A→D: PARENT_OF with A as parent;
  - E: low (0.004 related);
  - swapping the order flips only the direction;
  - no cell values in the evidence.
  - **C (false friend) fails:** related 0.8733. It is left failing and logged in `docs/NEGATIVE_RESULTS.md`. The test skips on CI, where there is no bundle.
- **Model cards:** `docs/model_cards/relation.md` and `direction.md`.
- **Weak results logged:** golden C; siblings mostly called PARENT_OF; TARGET_CHANGE recall 0.0122; F1 flattered by the class mix; direction leans on shape.
- **Tests:** full suite 1,207 passed, 1 failed (golden C, expected); ruff, format check and mypy clean.
- **Windows run by the owner (2026-12-23):** 1,201 passed, 7 skipped (Phase 4 golden, no bundle on that machine), in 11 min 27 s. The first attempt hung in `test_tracking.py`: on Windows, W&B reaches its local helper over `localhost`, which the test's network guard blocked. Fixed in 0b15794 (loopback allowed, everything else still blocked).
- **Exit gate:** validation metrics reported and models frozen. **Human checkpoint passed:** the owner reviewed the validation numbers and approved Phase 4 on 2026-12-23, keeping golden C as a known limit (D-048). The test split was not touched.

**Module loop 12: `models/train.py` (OWNER)**
- Brief: `docs/briefs/train.md`. The owner chose cross-fitted calibration, the highest threshold within the abstain budget, and a pickle plus JSON sidecar (D-044).
- Contract v1.0: `docs/contracts/train.md`. Tests: `tests/unit/test_train.py` and `tests/property/test_train_props.py` (28 test cases), on synthetic rows with 12 groups.
- The tests were checked against a throwaway implementation, then deleted (D-026): 18 of 20 planted bugs caught. The two left behave the same from outside: a missing "fewer groups than folds" check (GroupKFold raises the same `ValueError`) and a missing sidecar check (reading the file raises the same `FileNotFoundError`). Writing the tests also caught a mistake in one of my own hand-worked threshold examples (a floating-point edge at `1 − 0.8`), fixed before commit.
- Implementation: written by owner (0fc323a). Strict owner tests 28 of 28 pass, also with warnings turned into errors; full strict suite 1,166 passed; format check and mypy clean. CI failed on ruff only.
- Review round 1 (2026-12-22): 1 finding. The rest follows the contract step by step: seeded GroupKFold, the seed passed to every model, cross-fitted calibration with the raw fallback, the final calibrators on all out-of-fold chances, the threshold on cross-fitted chances, and the sidecar checked before unpickling.
  1. Blocker (CI): `# noqa: TRY004` on the `ValueError` in `load` names a rule this project doesn't turn on, so ruff reports an unused `noqa` (RUF100) and `make lint` fails. Fix: delete the comment; raising `ValueError` there is already fine.
  Noted, no change needed: `if np.any(train_par):` in `cross_validate` can't be false, because `RelationModel` already refuses training rows without PARENT_OF; if it ever were, direction chances would stay NaN and `choose_threshold` would refuse them later.
- Fix: aa1e262 (comment removed). Ruff check, format check and mypy clean; strict tests 28 of 28 pass. Review closed after round 2 (0 findings).
- Status: **loop closed on 2026-12-22.** Explain check: pass. Note for Phase 9: upload mode must never load an uploaded pickle.

**Module loop 11: `models/calibrate.py` (OWNER)**
- Brief: `docs/briefs/calibrate.md`. The owner chose Platt scaling everywhere, ECE with 10 equal-width bins, and a symmetric option for direction (D-043).
- Contract v1.0: `docs/contracts/calibrate.md`. Tests: `tests/unit/test_calibrate.py` and `tests/property/test_calibrate_props.py` (50 test cases).
- The tests were checked against a throwaway implementation, then deleted (D-026). The oracle showed a contract gap: scikit-learn refuses a single class, so the symmetric fit adds the mirrored copies (contract updated before commit). The first run missed 3 of 18 planted bugs; a test that the penalty stays light on separable data was added and catches the strong-penalty bug. The two left are equivalent from outside when applied alone: fitting an intercept on mirrored data gives about 0 and is then discarded, and keeping the intercept when none was fitted stores 0.0.
- Implementation: written by owner (a480f96, 5f440f1). Strict owner tests 50 of 50 pass, also with warnings turned into errors; full strict suite 1,138 passed; ruff check, format check and mypy clean; CI green.
- Review round 1 (2026-12-22): 1 finding, small. The Platt fit follows the contract (`alpha = 1e-4`, mirrored copies and no intercept when symmetric, the identifiability checks only when not symmetric), and the binning puts 1.0 in the top bin.
  1. Small risk: `_check_n_bins` accepts only Python `int`. A NumPy integer such as `np.int64(10)` is rejected with "must be an integer", while `True` is accepted as 1. Loop 12 may pass bin counts that come from NumPy. Suggest accepting NumPy integers too and rejecting `bool`.
- Fix: 214b0ef. NumPy integers are accepted and `bool` is rejected (checked here: `np.int64(10)` works; `True` and `2.0` raise `ValueError`). Review closed after round 2 (0 findings).
- Status: **loop closed on 2026-12-22.** Explain check: pass (Q1(a) on retry).

**Module loop 10: `models/direction.py` (OWNER)**
- Brief: `docs/briefs/direction.md`. The owner chose to train and average both ways, to train on all PARENT_OF pairs, and to pass the abstain threshold to `decide` (D-042).
- Contract v1.0: `docs/contracts/direction.md`. Tests: `tests/unit/test_direction.py` and `tests/property/test_direction_props.py` (32 test cases), on the synthetic rows from `tests/relation_helpers.py`.
- The tests were checked against a throwaway implementation, then deleted (D-026): 16 of 18 planted bugs caught. The two left behave the same from outside: averaging written as `(q(f) + 1 − q(swap)) / 2` (equal up to rounding; the contract's form guarantees exactly 0.5 for identical tables), and a missing length check (XGBoost raises the same `ValueError`).
- Implementation: written by owner (76a4fb0). Strict owner tests 32 of 32 pass; full strict suite 1,088 passed; ruff check, format check and mypy clean; CI green.
- Review round 1 (2026-12-22): 1 finding, documentation only. The formula follows the contract's exact form, it reuses loop 9's `XGB_PARAMS` and `swap_features`, it trains on the swapped copies with opposite targets, and the `decide` tie rule is right.
  1. Docs: the module docstring, point 3, says the threshold lives in a standalone `decide` function "not in this module", but `decide` is in this module. What is meant is that the threshold *value* isn't stored here. Point 1 says the swap gives "exactly" `1 − p`; the contract promises it only up to rounding (1e-12). It was exact on every row tried at review, but rounding can differ in general.
- Docstring fix: 87a299d. Both points corrected. Review closed after round 2 (0 findings).
- Status: **loop closed on 2026-12-22.** Explain check: pass. Note for loop 12: report the abstain rate on shuffle-only exact copies separately, since those are undecidable by design.

**Module loop 9: `models/relation.py` (OWNER)**
- Brief: `docs/briefs/relation.md`. The owner chose one edge-type model plus label models on parent pairs, both orders averaged, and no class weights (D-041). New dependencies: `scikit-learn` and the CPU-only XGBoost build.
- Contract v1.0: `docs/contracts/relation.md`. Tests: `tests/unit/test_relation.py` and `tests/property/test_relation_props.py` (32 test cases), on synthetic separable feature rows from `tests/relation_helpers.py`. They are skipped in `make test` and run strictly in `make test-owner`.
- The tests were checked against a throwaway implementation, then deleted (D-026). The first run missed 3 of 16 planted bugs; a test that the seed reaches XGBoost was added. Then 14 of 16 were caught. The two left: dropping the empty-input check changes nothing (XGBoost raises the same `ValueError`), and training without the swapped copies is nearly invisible from outside because prediction averages both orders; review will check that part by reading the code.
- Implementation: written by owner (920595f). Strict owner tests 32 of 32 pass; full strict suite 1,056 passed; ruff check and mypy clean. CI failed on the format check only.
- Review round 1 (2026-12-22), 3 findings, no correctness bugs. Read-only check done: `fit` trains on the swapped copies for both the edge model and the label models (the part the tests can't see).
  1. Blocker (CI): the file is not ruff-formatted, so `make lint` fails in CI. Fix: run the formatter on this one file.
  2. Small risk: `p_edge` and `p_related` come back as float32 (XGBoost's `predict_proba`), while `p_labels` is float64. Mixed types will reach calibration in loop 11. Suggest turning the probabilities into float64 before averaging.
  3. Nit: `swap_features` repeats the shape check that `_check_shape` already does; it could call it.
  Noted, no change now: `predict` doesn't compare the stored `feature_names` with the current list. The contract only asks to store it; the check belongs to loop 12, where models are saved and reloaded.
- Fixes: 436c8b8 (format only), 9088a47 (findings 2 and 3).
- Review round 2 (2026-12-22): findings 2 and 3 closed. Probabilities are float64 through a small `_proba64` helper, and `swap_features` calls `_check_shape`. Strict tests 32 of 32 pass; ruff check and mypy clean. 1 finding:
  1. Blocker (CI): the file is unformatted again. 9088a47 rewraps lines at 88 characters, while the project uses 100, so `make lint` fails in CI. Likely cause: an editor formatter (Black, or ruff without the project settings) ran on save. Fix: run the project formatter on the file, and check the editor's formatter.
- Format fix: 88c315e. Checked here: ruff format check, ruff check and mypy clean; strict tests 32 of 32 pass. Review closed after round 2.
- Status: **loop closed on 2026-12-22.** CI green on 88c315e. Explain check: pass. Note for loop 12: a label whose fold has no positives has undefined recall; skip it when averaging over folds.

**Module loop 8: `features/pair_features.py` (OWNER)**
- Brief: `docs/briefs/pair_features.md`. The owner chose two direction blocks plus differences, log-distinct weights and NaN for missing features (D-040).
- Contract v1.0: `docs/contracts/pair_features.md` (51 features). Tests: `tests/unit/test_pair_features.py` and `tests/property/test_pair_features_props.py` (28 test cases), with shared helpers in `tests/pair_feature_helpers.py`. They are skipped in `make test` and run strictly in `make test-owner`.
- The tests were checked against a throwaway implementation, then deleted (D-026). The first run missed 2 of 22 planted bugs (both about a shape-only SCALED pair); a test for that case was added, and then all 22 were caught.
- The owner implemented the module (9687f27). All 28 tests pass, the full suite passes in strict mode (821), ruff and mypy are clean.
- Review round 1 produced 2 findings:
  1. the module docstring swaps the two directions: it says `ba_*` treats a as the parent, but the code and the contract use `ab_*` for that (docs);
  2. when both row sketches have rows but none of the child's rows fall under the shared threshold, `estimate_row_containment` returns 0.0, so "no comparable rows" reads as "no overlap"; a gap in contract v1.0 (the assistant's), raised for the owner to decide (risk).
- The owner chose NaN for finding 2. Contract v1.1: row containment is `NaN` when either side has no row under the shared threshold. New test `test_row_containment_nan_when_a_side_has_no_comparable_row` (29 test cases); it fails on 9687f27 and passed against a scratch copy with the change, which was then deleted.
- The owner fixed both findings (a152139, a380741): row containment checks both sides against the shared threshold, and the docstring names the directions correctly. All 29 tests pass, the full suite passes in strict mode (822), ruff and mypy are clean.
- Review round 2 had 0 findings.
- Status: **loop closed on 2026-12-22.** Explain check: pass. A note from it for loop 12: save `FEATURE_NAMES` with each frozen model and check it before scoring.

## Phase 3: candidate search and aligner (started 2026-12-21), branch `Caesar/phase-3-candidates`

**Plan approved as proposed (2026-12-21):** D-032.

**Assistant work after the owner loops (2026-12-21)**
- `datasetdna/index/store.py`: SQLite fingerprint store with an exact JSON codec for sketches; the owner's index is rebuilt in memory from it (D-036). 14 tests.
- Golden tests, Phase 3 (`tests/golden/test_golden_phase3.py`, 7 tests): A is in the top 2 suspects of B and D; B and D align with A column by column with the right rounding steps; C has no value evidence on income; E scores far below a real child; hidden names change none of this.
- Scale test (`eval/scale_test.py`, `tests/golden/test_scale.py`, 1,000 tables in CI): with 10,000 generated tables, A still ranks 2nd for B and 4th for D (`results/phase3_scale_test.json`); comparisons avoided at K = 10 is 0.999; building the index took 0.58 s. Sketching dominates the time (858.58 s for 10,000 small tables). One query took 2.0268 s at 10,000 tables against 0.0017 s at 1,000; a review-time profile at 3,000 tables showed linear growth, so this looks like a one-off pause (not yet confirmed).
- Corpus (`eval/phase3_corpus.py`, D-037): every distinct train+val table sketched once at D3/32 KiB, plus 1,242 hidden-name copies, with column-level truth from the recipes. One base (openml:42705, 400,000 rows by 101 columns) did not finish within the run limits; its pairs are skipped and counted (`pairs_skipped_no_sketch`).
- Candidate recall (`results/phase3_candidate_recall.json`, 1,380 queries over 2,241 tables): recall@10 0.7167, recall@25 0.8181, recall@50 0.842, MRR 0.3197. The parent gets no score at all in 0.1326 of queries. By kind, recall@10: parent_child 0.7654, grandparent 0.6739, merge 0.3696. Comparisons avoided at K = 25: 0.9888. Median query 0.02915 s, p95 2.65475 s. Hidden names: recall@10 0.7326 (no loss). For false friends, the real table is in the top 10 in 0.5507 of cases: Phase 4 must reject these.
- Diagnostics (`results/phase3_diagnostics.json`): 144 of 1,244 children (0.1158) have no indexable column, because all their columns are low-cardinality and the index skips those (D-033). This explains most unscored parents. In 47 of 1,242 children, hiding names changes the number of indexable columns, because the canonicalizer reads names when it infers a kind.
- Transform detection (`results/phase3_transform_detection.json`, 1,380 pairs): partner accuracy 0.6755 over all child columns, 0.8233 averaged over 138 bases (minimum 0.1451). With the partner right, exact is called exact 115,923 times out of 115,986; scaled is always scaled (225); rounded is split between rounded (75) and exact (64); binned is mostly binned (35 of 52). The found step or bin count equals the truth in 0.257 of the 214 cases. New columns: recall 0.8505 (107). Dropped columns: precision 0.3111, recall 0.41. Hidden names: partner accuracy 0.5299. Whole pairs fully right: 0.3797.
- Where it fails, in plain words: wide tables with many columns that hold the same small set of values (the matcher sees true ties, and names only break ties last); children made only of low-cardinality columns (the index cannot see them); merges (the other parts outrank the parent); rounding to a step that whole numbers already sit on (called exact); one-hot and noise (no detector, by design D-034).
- Metric targets: D-038, approved by the owner with Phase 3.
- Windows fix (131cf50): where `fork` is missing, the recall experiment runs its queries in one process. The owner confirmed the full suite passes on Windows.
- openml:42705 finished sketching after the results were written. The owner approved Phase 3 without a rerun, so the committed results still skip its pairs.
- **Phase 3 approved by the owner on 2026-12-22** ("Approved start phase 4").

**Module loop 7: `align/column_matcher.py` (OWNER)**
- Brief: `docs/briefs/column_matcher.md`. The owner chose the loop 6 score weighted by evidence strength, and scipy's `linear_sum_assignment` as the solver (D-035). `scipy` is now a runtime dependency, and `scipy-stubs` a dev dependency for mypy.
- Contract v1.0: `docs/contracts/column_matcher.md`. Tests: `tests/unit/test_column_matcher.py` and `tests/property/test_column_matcher_props.py` (35 test cases), using the shared helpers in `tests/lsh_helpers.py` and `tests/transform_helpers.py`. They are skipped in `make test` and run strictly in `make test-owner`. Two end-to-end tests use real mutations, one with deliberately misleading column names.
- The tests were checked against a throwaway implementation, then deleted (D-026). All 16 planted bugs were caught, including a greedy solver, a minimizing solver, flooring after solving, and name-based ordering.
- The owner implemented the module (91d02db). All 35 tests pass, the full suite passes in strict mode (946), ruff and mypy are clean, and CI is green. A self-match of a 100-column table took 0.13 s here (about 13 microseconds a cell; a review-time measurement, not a committed result).
- Review round 1 produced 2 findings:
  1. the result matrix is pre-filled with `None` under a `type: ignore[list-item]` (style; the same theme as loops 5 and 6);
  2. the docstring says a value match "always" outranks a shape lookalike, but an exact score below 0.8 loses to a perfect scaled fit (0.8) (docs).
- The owner fixed both findings (dae8060): each matrix row is built from its `pair_score` tuples, so no `type: ignore` is left, and the docstring now says the weights tilt the contest without deciding it, with the 0.7 against 0.8 example. The full suite passes in strict mode (946), ruff and mypy are clean, and CI is green.
- Review round 2 had 0 findings.
- Explain check, first answers: Q1 and Q2 pass, Q3 needs a retry. Q2 showed a weak test: with mirrored input orders, `test_identical_sketches_tie_broken_by_name` also passed without the canonical sort. The assistant changed its parent order so it now fails without the sort; only the shuffle property test had caught that before.
- Status: **loop closed on 2026-12-21.** Explain check: pass, after one retry on Q3. Notes from it: (1) maximizing the total can prefer two borderline pairs (0.5 + 0.5) over one strong pair (0.95); Phase 4 may revisit this. (2) A one-hot child column pairs with its parent as RECODED (2/3 × 0.8, about 0.53, just above the floor), and its siblings come out as new.

**Module loop 6: `align/transforms.py` (OWNER)**
- Brief: `docs/briefs/transforms.md`. The owner chose "score every detector, pick the best" and "noise is left as unknown" (D-034).
- Contract v1.0: `docs/contracts/transforms.md`. Tests: `tests/unit/test_transforms.py` and `tests/property/test_transforms_props.py` (110 test cases, counting parametrized ones), with shared helpers in `tests/transform_helpers.py`. They are skipped in `make test` and run strictly in `make test-owner`. Ten end-to-end tests use real mutations, canonicalized and sketched by the owner's earlier modules.
- The tests were checked against a throwaway implementation, then deleted (D-026). 24 of 25 planted bugs were caught. The 25th (dropping the method check) changes nothing, because `estimate_containment` raises on its own.
- The owner implemented the module (81e78bb). All 110 tests pass, the full suite passes in strict mode (911), ruff and mypy are clean, and CI is green.
- Review round 1 produced 3 findings:
  1. `scores` is a `MappingProxyType`, so a `TransformResult` cannot be pickled or deep-copied; worker processes in the Phase 3 experiments would fail (risk);
  2. two `type: ignore[index]` comments where the type could be narrowed (style);
  3. the module docstring explains noise as "outside the tolerances", but small noise is stopped by the near-identity rule and larger noise by the distinct-count rule (docs).
- The owner fixed all 3 findings (18fe2b1): `scores` is a plain dict (results now pickle and deep-copy), the quantiles are narrowed through a local name, and the docstring names the real noise gates. All 110 tests pass, the full suite passes in strict mode (911), ruff and mypy are clean, and CI is green.
- Review round 2 had 0 findings.
- Status: **loop closed on 2026-12-21.** Explain check: pass, after one retry on Q2. A note from it for the detection experiment: a parent of whole numbers rounded to 10 comes out EXACT (contract section 8). Two clues could separate it from a row sample: the child's `n_distinct` falls to about a tenth, and the child's own step-10 level would match its exact sketch (its values already sit on the grid).

**Module loop 5: `index/lsh.py` (OWNER)**
- Brief: `docs/briefs/lsh.md`. The owner chose an inverted index on bottom-k hashes, exact values only (D-033).
- Contract v1.0: `docs/contracts/lsh.md`. Tests: `tests/unit/test_lsh.py` and `tests/property/test_lsh_props.py` (30 tests), with shared helpers in `tests/lsh_helpers.py`. They are skipped in `make test` and run strictly in `make test-owner`.
- The tests were checked against a throwaway implementation, then deleted (D-026). All 10 planted bugs were caught; 2 planted changes did not alter behaviour.
- The owner implemented the module (3ea2bd1). All 30 tests pass, the full suite passes in strict mode (801), ruff and mypy are clean, and CI is green.
- Review round 1 produced 3 findings:
  1. a query re-scans the query hashes once per candidate column, which is slow when a common hash has a long posting list (risk);
  2. helper parameters typed `object`, with 4 `type: ignore` comments (style);
  3. two checks that can never be true (style).
- The owner fixed all 3 findings (d9ef81d): one pass over the query hashes, with the same summation order. All 30 tests pass, the full suite passes in strict mode (801), ruff and mypy are clean, and CI is green.
- Review round 2 had 0 findings.
- Status: **loop closed on 2026-12-21.** Explain check: pass. A note from it: a test that proves `query` never scans every table should watch what a scan would iterate (`_tables` or `_column_hashes`), with decoy tables.

## Phase 2: canonicalizer and fingerprints (started 2026-12-20), branch `Caesar/phase-2-fingerprints`

**Plan approved as proposed (2026-12-20):** three designs built from the owner's own building blocks (D-023), hand-written MinHash and bottom-k (D-024), 32 KiB default budget (D-025).

**Experiment: three designs at three budgets (assistant), done 2026-12-21**
- Harness `eval/fingerprint_experiment.py` with 23 tests, plus privacy tests `tests/integration/test_fingerprint_privacy.py` (7 tests). Method: D-030.
- Run on all 2,085 train+val pairs (139 bases), never test. 0 failed pairs. Result: `results/phase2_fingerprint_designs.json` (commit fb46f71, clean tree).
- Timing figures in the result mix two harness versions (before and after the hashing memo). They are indicative only.
- Main findings, from the result file:
  1. Exact column containment is accurate for all designs. D3 (bottom-k) is best: MAE 0.0154 at 32 KiB, against 0.0219 for D1 and 0.023 for D2.
  2. Error grows when the child is far smaller than the parent. For D3/32, MAE is 0.2439 when the child is below 1% of the parent's rows (123 columns), and 0.0011 between 50% and 100%.
  3. Rounded levels rarely survive the budget (0.196 of 9.21 levels kept at D3/32).
  4. Row sketches are accurate when present, but missing on one side in 55% of usable D3/32 pairs.
  5. At 32 KiB, 18% of tables stay over budget even at the smallest step (D3: 0.1818).
  6. Column containment alone cannot reject false friends.
- Logged in `docs/NEGATIVE_RESULTS.md` (4 entries).
- Phase report sent. **Owner checkpoint (2026-12-21): D3 at 32 KiB** (D-031). The choice is in `configs/default.yaml` and read by `datasetdna/fingerprint/settings.py`. The row sketch stays as is for now.
- Status: Phase 2 work complete; waiting for "approved, start phase 3".

**Module loop 4: `fingerprint/row_sketch.py` and `fingerprint/table_sketch.py` (OWNER)**
- The owner chose two designs before the contracts: D-028 (rows picked on coarse hashes; coarse and exact hashes stored) and D-029 (over-budget tables shrink in a fixed order, then are flagged; no column dropped).
- Brief: `docs/briefs/row_and_table_sketch.md`. Contracts v1.0: `docs/contracts/row_sketch.md` and `docs/contracts/table_sketch.md`.
- Tests: `tests/unit/test_row_sketch.py`, `tests/property/test_row_sketch_props.py`, `tests/unit/test_table_sketch.py` and `tests/property/test_table_sketch_props.py`, 58 tests in all. They are skipped in `make test` and run strictly in `make test-owner`.
- The tests were checked against a throwaway implementation, then deleted (D-026). All 20 planted bugs were caught.
- The owner implemented both files (baf88ab). All 58 tests pass. `sketch_table` builds each column sketch once and slices it down, using the loop 3 prefix properties. CI is red on one `ruff check` rule.
- Review round 1 produced 3 findings:
  1. CI fails on an unused `noqa` comment (`RUF100`) in `table_sketch.py`;
  2. the `row_sketch.py` docstring says the estimator matches on coarse hashes by default, but it matches on exact hashes unless told otherwise;
  3. row sketching is slow on big tables (per-row Python loops, and one rebuild per row cap in `sketch_table`) (low priority).
- One note for the experiment, no action needed now: most of the time of a D2 or D3 table sketch goes to `hash_column_rounded` (loop 2), which rounds and hashes one value at a time.
- The owner fixed all 3 findings (332c96d): scoring now works a whole column at a time, and `sketch_table` hashes and scores rows once per table. All 58 tests pass, the full suite passes in strict mode, ruff and mypy are clean, and CI is green. The contract moved to v1.1 to match the owner's `settings=None` default.
- Review round 2 produced 1 finding (low priority, may be deferred): `anchor_hashes` rounds and hashes every numeric cell, with no cache, and is now most of a row sketch's time.
- The owner answered the explain check without changing `anchor_hashes`, so that finding is recorded as deferred, as allowed.
- Status: **loop closed on 2026-12-20.** Explain check: pass.

**Module loop 3: `fingerprint/column_sketch.py` (OWNER)**
- Brief: `docs/briefs/column_sketch.md`. Contract v1.0: `docs/contracts/column_sketch.md`.
- Tests: `tests/unit/test_column_sketch.py` and `tests/property/test_column_sketch_props.py`, 67 tests in all. They are skipped in `make test` and run strictly in `make test-owner`.
- The tests were checked against a throwaway implementation, then deleted (D-026). It found one wrong test, which was fixed. All 20 planted bugs were caught.
- D-027: the size budget is enforced in `table_sketch.py` (loop 4). This module reports its exact size.
- The owner implemented the module (0848af0). All 67 tests pass locally. CI is red on `ruff format --check`.
- Review round 1 produced 4 findings:
  1. CI fails on formatting (two places);
  2. `minhash_signature` builds a full rows-by-k matrix, so memory grows with column size times k;
  3. `decimal_histogram` calls `decimal_places` once per row (low priority, but slow on large columns);
  4. `value_shape` maps non-letters such as Roman numerals to `A`, against the contract. Two test cases were added.
- The owner fixed all 4 findings (1fcb4bc). All 69 tests pass, the full suite passes in strict mode, ruff and mypy are clean, and CI is green.
- Review round 2 had 0 findings. One note, no action needed now: `decimal_histogram` is still slow when almost every value is distinct. If the Phase 2 experiment finds it too slow, it can be vectorized later.
- Status: **loop closed on 2026-12-20.** Explain check: pass. A limit found during it is logged in `docs/NEGATIVE_RESULTS.md`: both sketches weaken when one set is far bigger than the other.

**Module loop 2: `fingerprint/hashing.py` (OWNER)**
- Brief: `docs/briefs/hashing.md`. Contract v1.0: `docs/contracts/hashing.md`.
- Tests: `tests/unit/test_hashing.py` (with the frozen `KNOWN_ANSWERS`) and `tests/property/test_hashing_props.py`, 116 tests in all. They are skipped in `make test` and run strictly in `make test-owner`.
- The tests were checked against a throwaway implementation, then deleted (D-026). 15 planted bugs were caught. 3 planted changes did not alter behaviour, so no test can catch them.
- The owner implemented the module (b400ffe). All 116 tests pass locally. CI is red on `ruff format --check` (one line).
- Review round 1 produced 4 findings:
  1. CI fails on formatting (line 149);
  2. integers at or above 2**53 lose precision before hashing, so large distinct IDs share hashes (a contract gap);
  3. `hash_column_rounded` rounds every row instead of every distinct value (low priority);
  4. the docstring names a contract file that does not exist.
- The owner agreed to fix finding 2. Contract v1.1: integers are written exactly, never through a float. 11 new tests were added, checked against throwaway code, then deleted (D-026). All known-answer values are unchanged.
- The owner kept the doc file names as `docs/briefs/hashing.md` and `docs/contracts/hashing.md`.
- The owner fixed findings 1, 2 and 3 (32cd6a6). All 127 hashing tests pass, the full suite passes in strict mode, ruff and mypy are clean, and CI is green.
- Review round 2 had 1 finding, carried over from round 1: the docstring still named `docs/contracts/hashing-contract.md` (finding 4). The owner fixed it (3e0fd75). CI is green.
- Status: **loop closed on 2026-12-20.** Explain check: pass.

**Module loop 1: `canonical/types.py` and `canonical/canonicalize.py` (OWNER)**
- Brief: `docs/briefs/canonical.md`. Contract v1.0: `docs/contracts/canonical.md`.
- Tests: `tests/unit/test_canonical_types.py`, `tests/unit/test_canonical.py` and `tests/property/test_canonical_props.py`, 125 tests in all. They are skipped in `make test` and run strictly in `make test-owner`.
- The tests were checked against a throwaway implementation, then deleted (D-026).
- The owner implemented both files (4253822, 432ac6b). All 125 tests pass and CI is green. The owner also found a contract mismatch: v1.1 makes `low_cardinality` follow `max_categories`.
- Review round 1 produced 4 findings:
  1. nullable booleans from Parquet came out CATEGORICAL (a contract gap);
  2. float16 is not handled like float32;
  3. per-value loops are slow (low priority);
  4. docstrings name an old contract version.
- The owner agreed to contract v1.2, which covers findings 1 and 2. 7 new tests were added, checked against throwaway code and then deleted (D-026).
- The owner fixed findings 1, 2 and 4 (2822675) and left finding 3 (speed) for later, as allowed.
- Review round 2 had 0 findings. All 132 canonical tests pass, the full suite has 480 passed, and ruff and mypy are clean.
- Status: **loop closed on 2026-12-20.** Explain check: pass.

## Phase 1: benchmark generator and ground truth (started 2026-12-13), branch `Caesar/phase-1-benchmark`

**Status:** the `benchmark/mutations.py` (OWNER) module loop is closed on 2026-12-13. The owner wrote it in commits 4986b5b, 544cf8a and 22121b7. Contract v1.3. 225 of 225 contract tests pass, and CI is green (https://github.com/Gajanan0530/DatasetDNA/actions/runs/49111477974). The three review rounds produced 10 findings, then 2, then 0. Explain check: pass. The owner also found two bugs in the assistant's property tests (all-missing `f` from the strategy; sampling before rounding); both were fixed in the tests.

**Done so far (ASSISTANT)**
- Network: the personal environment `datasetdna` was approved (D-011). Research pass 2 is in `docs/RESEARCH_NOTES.md`; most items are now verified.
- `docs/contracts/mutations.md`: the contract.
- Contract tests for `benchmark/mutations.py`:
  - `tests/unit/test_mutations.py`
  - `tests/property/test_mutations_props.py`
  - They are skipped in `make test` and run strictly in `make test-owner`.
- Shared test helpers: `tests/tables.py` (seeded mixed-type table) and `tests/conftest.py` (derandomized hypothesis profile).

**Base tables (ASSISTANT)**
- Registry: 165 OpenML tables from 4 suites, 151 families, 28 publishable (`results/phase1_registry_summary.json`; D-018, D-019).
- Download: 165 of 165 files, 1,031,157,768 bytes, approved by the owner over the 1 GB limit (D-020; `results/phase1_fetch_all.json`). Two files are truncated on OpenML's server (`docs/NEGATIVE_RESULTS.md`).

**Benchmark (ASSISTANT)**
- Code:
  - `benchmark/recipes.py`, `benchmark/generate.py`
  - `benchmark/split.py`, `benchmark/manifest.py`
  - `benchmark/build_benchmark.py`, `benchmark/spot_check.py`
  - Tests use in-memory tables only. Design: D-021.
- v1: 2,445 pair recipes (`results/benchmark_v1_stats.json`). Superseded by v2 because its false friends were too easy (D-022).
- v2: see `results/benchmark_v2_stats.json` and the spot-check sheet `results/phase1_spot_check_v2.md`.

**Human checkpoint passed (2026-12-13).** The owner checked all 30 pairs in `results/phase1_spot_check_v2.md`: steps, edge, labels and both column summaries. The owner reconciled every row and column count they could verify, and all 30 were ticked. Notes from the owner's review:
- Pairs #16 (integer-coded category recoded), #14 (EXACT_COPY dropped inside a longer chain; relabel keeps 2 classes) and #8 and #17 (float64 output, noise inflating distinct counts) exercise earlier `mutations.py` review fixes, and they behave correctly.
- #3: the owner expected 280 train rows and saw 281. The stored `test_frac` is exactly 0.4636, and 0.4636 x 522 = 241.9992. The contract's `floor` gives 241 test rows, so 281 train rows is correct.
- #13: a false-friend missing count of 15 vs 16 is expected sampling variation.

**Follow-up done:** `fetch` now also checks each file's Parquet footer and lists incomplete files in its summary (`incomplete_parquet`).

**Exit gate:** benchmark built (v2) with a stats report, and the 30-pair spot check passed. The Phase 1 report has been sent. Waiting for "approved, start phase 2".

## Phase 0: foundations and spec lock (2026-12-13), branch `Caesar/phase-0-foundations`

**Status:** exit gate passed (CI green: https://github.com/Gajanan0530/DatasetDNA/actions/runs/49090998211). Owner checkpoint passed on 2026-12-13: taxonomy confirmed exactly as in the spec; hub list approved (Kaggle stays a stretch hub, see D-010); `docs/OWNERSHIP.md` approved.

**Built (all ASSISTANT)**
- uv project:
  - `pyproject.toml`, `uv.lock`, `.python-version`
  - ruff, mypy (strict), pytest, hypothesis, pytest-cov
  - `.pre-commit-config.yaml`
  - `Makefile`: `test`, `test-owner`, `lint`, `golden` and `clean-data` work. `eval`, `reproduce` and `demo` are stubs that exit 1 on purpose.
  - CI: `.github/workflows/ci.yml`
- `datasetdna/config.py`, `configs/default.yaml`, `datasetdna/logging.py` (JSON lines), `datasetdna/cli.py` (stub).
- An empty package skeleton. No OWNER files exist.
- Golden example: `tests/golden/generate.py` and its tests.
- Builder Mode:
  - `docs/OWNERSHIP.md` (draft)
  - `.claude/settings.json`: 18 deny rules
  - `tests/owner.py`
  - `tests/unit/test_ownership_guardrails.py`
- Docs:
  - `SPEC.md`, `DECISIONS.md` (D-001 to D-009), `RESEARCH_NOTES.md`
  - stubs: `NEGATIVE_RESULTS.md`, `ARCHITECTURE.md`, `CLAIMS.md`
  - an empty `contracts/` folder

**Deny-rule proof:** a Write to `benchmark/mutations.py` was refused with "File is in a directory that is denied by your permission settings", and the file was not created.

**Tests:** `make test` 35 passed, 0 failed; `make lint` clean (ruff, ruff format --check, mypy strict).

**Open items**
- Research sources on blocked hosts: resolved in Phase 1 (D-011, research pass 2).

## Explain-check log

| Module | Date | Result |
|---|---|---|
| `benchmark/mutations.py` | 2026-12-13 | pass. Q1 (row-map chaining): pass. Q2 (recode under row shuffle): pass with a note: the answer opened with "yes" but correctly concluded that the mapping is not stable, because `unique()` follows first-appearance order. Q3 (proving no invented rows): pass. |
| `canonical/types.py`, `canonical/canonicalize.py` | 2026-12-20 | pass. Q1 (why the ID rule needs both checks): pass. Q2 (float32 without the shortest-text step): pass; correctly traced it to wrong decimals and mismatched hashes downstream. Q3 (a test that would have caught nullable booleans): pass, with a note: a single before-and-after pair catches this case, while a property such as "one extra missing value never changes the kind, except where a rule says so" would catch the whole class. |
| `fingerprint/hashing.py` | 2026-12-20 | pass. Q1 (large integers in exact and rounded hashing): pass; correctly saw that `hash_column_rounded` converts to float first and that this loss is acceptable. Q2 (why the ladder keeps the finest steps): pass, with a note: the coarse ladders of parent and child would still overlap in the middle; the real failure is that the parent's finest steps, where real rounding happens, get dropped. Q3 (reserved missing hash): pass. |
| `fingerprint/column_sketch.py` | 2026-12-20 | pass. Q1 (why bottom-k needs a shared threshold): pass. Q2 (MinHash on a small subset of a big set): pass, with a note: bottom-k also weakens at this size ratio, because only about one of the child's values survives the shared cut; logged in `docs/NEGATIVE_RESULTS.md`. Q3 (why a 4-value column is sensitive despite one-way hashes): pass. |
| `fingerprint/row_sketch.py`, `fingerprint/table_sketch.py` | 2026-12-20 | pass. Q1 (why a dropped column can't lower a row's score): pass, with a note: the written chain was in the wrong order (it should read parent score <= child score <= t), though the conclusion was right. Q2 (why rounded B still picks A's rows, and why `coarse` is needed): pass, with a note: coarse hashes match only where 2 significant figures is at least as coarse as the child's rounding, so incomes below 10,000 can differ. Q3 (why slicing equals rebuilding): pass on the three properties, with a correction: the test that compares sliced and rebuilt sketches is `test_picks_the_first_step_that_fits`, not the order-free property test. |
| `index/lsh.py` | 2026-12-21 | pass. Q1 (why skip sensitive columns, and whether IDF alone would do): pass; correctly saw that a near-universal hash keeps an IDF near log 2, not 0. Q2 (a 1% child of a 100,000-value parent at k = 16): pass; about 0.16 expected shared hashes. Q3 (testing that `query` never scans every table): pass, with a note: since the round 1 fix `query` no longer reads `_column_hashes`, so a counter there proves nothing; watch what a scan would iterate instead. |
| `align/transforms.py` | 2026-12-21 | pass. Q1 (why the level path subtracts `c_exact`): pass; one stray value would let raw `c_max` beat EXACT. Q2 (whole numbers 0 to 999 rounded to 10): first answer used containment in the wrong direction (parent in child) and said ROUNDED wins; the right answer is `c_exact` about 1.0, so EXACT wins. Retry: pass; named `n_distinct` (about a tenth) and the child's own step-10 level equal to its exact sketch. Q3 (why SCALED is last): pass; it is the most permissive claim, and the fallback tie gives the same score. |
| `align/column_matcher.py` | 2026-12-21 | pass. Q1 (floor before solving): pass; `AX=0.45, AY=0.5, BX=0.5, BY=0.95` gives two pairs with the floor first and one pair with it after. Q2 (why sort, why name last): pass with a correction; the mechanism was right, but the named test also passed without the sort (mirrored input orders), so the assistant fixed that test (0bc7d22). Q3 (one-hot): first answer said no column clears the floor; in fact one pairs as RECODED at about 0.53. Retry: pass; 2/3 × 0.8, one pair, two new, chosen by canonical order. Small note: `score_recoded` uses child/parent distinct counts and gives 0 when the child has more, not min/max. |
| `features/pair_features.py` | 2026-12-22 | pass. Q1 (why two direction blocks): pass; row ratios 0.6 and 1/0.6, B's values sit inside A's but not the reverse, and a symmetric maximum would look the same both ways. Q2 (inserting a feature mid-list): pass, with a note: an insertion also changes the length, so XGBoost would raise on the feature count; the silent case is a reorder or a swap that keeps the length. Storing the name list with the model and checking it at prediction time catches both. Q3 (testing that only the names group reads names): pass; renaming every column consistently and recomputing the alignments must leave every other group unchanged, with the false alarm from identical sketches decided by name. Small note: the test uses arbitrary tables, not tables with identical sketches; it excludes identical sketches within a table on purpose. |
| `models/relation.py` | 2026-12-22 | pass. Q1 (why the output is order-free, and what training on swapped copies adds): pass; the swap is its own inverse, and without swapped training rows the output stays order-free but the reversed half of each average comes from an orientation the model never saw. Q2 (label models on parent pairs only): pass; `p_labels` is conditional on PARENT_OF, so the joint chance is `p_edge[PARENT_OF] × p_labels`, and "no" rows for non-parents would make the label models relearn the edge question. Q3 (single-class labels): pass, with a note: in XGBoost 3.5 an all-"no" target trains without error and returns about 0.999999 for "no" (near 0, overconfident), while an all-"yes" target raises `ValueError` (it expects class 0 to exist). So one case would crash and the other would be silently overconfident, and the constant avoids both. Also, if the held-out part has no positives either, that label's recall for the fold is undefined, so loop 12 must skip it when averaging rather than count it as 0. |
| `models/direction.py` | 2026-12-22 | pass. Q1 (what the averaging cancels): pass; a constant `q` gives 0.5 everywhere, so any output that ignores which table is `a`, the "parent first" shortcut, collapses to undetermined. Q2 (choosing the threshold): pass; 0.7 is the only row that meets both aims, accuracy is measured on decided pairs only, and tuning on the test set would fit the reported numbers to it. Q3 (exact copies): pass, with a correction to the question's own premise: in the benchmark, EXACT_COPY comes from two mutations. `shuffle` reorders rows, and sketches ignore order, so the feature row equals its swap and scores exactly 0.5. `add_id_column` adds a fresh ID column, so the child has one more column; that row is not symmetric, and the model can (correctly) see a direction. So the abstain floor is the share of shuffle-only copies, not of all EXACT_COPY pairs. |
| `models/calibrate.py` | 2026-12-22 | pass. Q1 (why out-of-fold chances): first answer to (a) had the effect reversed (it said the calibrator would learn to shrink 0.95 and then overcorrect on new pairs). Retry: pass; on its own training rows a 0.95 is almost always right, so the calibrator leaves it alone and new pairs stay overconfident. (b) pass: calibrating and measuring on the same data is circular. Q2 (reading `a_` and `b_`): pass; 0.9 becomes about 0.75 (overconfident raw model), 0.5 becomes about 0.60 (raw model biased low), and a monotone curve can't fold 0.3 and 0.7 together without flattening to `a ≈ 0`. Q3 (limits of ECE): pass; the constant 0.8 model has ECE 0 and Brier 0.16, so ECE needs Brier or AUC beside it; without the top-bin cap a chance of 1.0 would fall outside every bin and silently drop out of ECE. |
| `models/train.py` | 2026-12-22 | pass. Q1 (why group by base): pass; a pair-level split lets the model learn a base from its sibling pair, so the numbers are optimistic; the hand-fit comparison checks what the training loop actually did, not just the fold assignment. Small note: it also catches a seed that isn't passed on to the models. Q2 (calibrators in the bundle): pass; in-sample chances of the final model are overconfident, and out-of-fold chances are the best stand-in for new data. The fold models are a little weaker, so the bundle may be slightly under-confident, a smaller error than the alternative. Small note: the answer first calls this mismatch one-directional, then "roughly symmetric"; it is one-directional (toward 0.5), just small, and not guaranteed. Q3 (pickle and sidecar): pass; the sidecar is a compatibility check, not a security boundary, and the API must never unpickle an uploaded file. |
| `eval/metrics.py` | 2026-12-23 | pass. Q1 (why redraw whole bases): pass; pairs of one base share names, value quirks and sizes, so their mistakes move together, and pair-level redraws treat 360 correlated pairs as independent, giving too narrow an interval; a base drawn twice puts all its pairs in twice. Q2 (undefined vs zero): pass; `[1, 1]` vs `[0, 0]` gives precision `None`, recall 0.0, F1 0.0, and `[0, 0]` vs `[0, 0]` gives all `None`; a missed positive is a measured failure, no positive at all is nothing to measure, and counting undefined folds as 0 would drag rare labels down. Q3 (seeds and order): pass; re-seeding inside the loop repeats one resample 1,000 times, and without a fixed group order the same picks select different bases in two correct-looking versions. |
| `fingerprint/hashing.py` v1.2 (subnormal fix) | 2026-12-23 | pass. Q1 (why compare `decimals` with `max_10_exp`): pass; it is the exact overflow condition, a flat step cut-off guesses, and catching the NaN afterward first triggers a `RuntimeWarning` that fails a warnings-as-errors run. Q2 (why bit-for-bit unchanged): pass; the stored sketches are hashes of the rounded values, so any change on the working path would silently change hashes the frozen model was trained on. Q3 (why skipping `np.round` is safe only for tiny steps): pass, with a note: also, the benchmark's resolution ladder never produces a subnormal step, so invariant 9 is never exercised on the new branch. |
| `graph/builder.py` | 2026-12-24 | pass. Q1 (transitive reduction): pass; reachability is unchanged, and A→C survives as a `DroppedLink` and an `AncestorLink` from the path. Q2 (weakest arrow, tie rule): pass; tied to the order-free guarantee. Q3 (product along a path): pass, with a note: the two links share the middle table, so they are not truly independent; the product is a simple, cautious model, and a chain is weaker than its weakest link (0.9 × 0.9 = 0.81). |
| `graph/families.py` | 2026-12-24 | pass. Q1 (families ignore direction; dropped links stay out): pass, with a note: a dropped link joins two tables that the rest of its path or cycle already joined when it was dropped, so including it would rarely change a family; leaving it out keeps families defined by what the graph shows. Q2 (at least one root; several roots without a mistake): pass; walking up parents must end because the arrows are acyclic; a MERGE child's two parents, or two trees joined only by an undirected link. Q3 (common parent wins; dates doubled common-parent siblings, 6 to 12): pass; two kept arrows explain the link, and the dates turned undirected PARENT_OF links into arrows, giving more tables a shared parent. |

## Phase 9: API and upload mode (branch `Caesar/phase-9-api`)
- Plan approved 2026-12-24 (D-072): both upload paths, nothing kept, OpenAPI from Pydantic. No owner loop: `datasetdna/api/` and the CLI are assistant files; the API calls the owner's `sketch_table`, `canonicalize`, `CandidateIndex`, `match_columns`, `build_dag` and `build_families` unchanged.
- Built (assistant): `datasetdna/api/schemas.py` (response and request models), `service.py` (answers as plain functions: search, dataset, relatives, edge with column mapping and "why this direction", family, lookup), `upload.py` (format sniffing, safe reading, temp folder deleted in `finally`, stale-folder sweep, sketch validation), `openapi.py` (OpenAPI 3.1 and a docs page), `app.py` (Flask factory, one error shape, index reread on change). CLI: `datasetdna fingerprint`, `lookup`, `serve`. `docs/API.md`. Flask 3.1 added.
- Tests: 21 contract tests (every endpoint against its model, errors, OpenAPI lists every route), 22 upload tests (CSV, TSV, semicolon, Parquet, local sketch; pickle, zip, gzip, binary, empty and header-only refused; 413; parse errors quote no cell; nothing left in temp; the index unchanged), 6 privacy tests (no text cell, no row-level tuple, no sketch hash in any response), 7 service tests (every direction source and placement), 3 CLI tests, and 4 golden end-to-end tests with the frozen model.
- **Exit gate:** contract tests pass; the golden example works end to end through the API: A is the root with B and D as children and B and D as siblings; B's relatives are A (parent) and D (sibling); looking up B's file and B's local sketch against an index without B gives A as parent and D as sibling, and leaves the index and the temp folder unchanged.
- Manual check on the Phase 8 crawl index with the frozen model: 96 tables, 214 pairs, `GET /api/datasets/openml:62/relatives` shows BNG(zoo) as zoo's parent, the known wrong-way error (NEGATIVE_RESULTS, Phase 8).
- **Phase 9 approved by the owner (2026-12-24, D-073).**

## Phase 10: web UI (branch `Caesar/phase-10-ui`)
- Plan approved 2026-12-25 (D-074): local SQLite feedback, screenshots from the Phase 8 crawl index plus a golden lookup, low confidence below 0.6. No owner loop: `web/` and the API additions are assistant files.
- API additions (assistant): `GET /api/graph` (the map, with filters), `POST /api/feedback` (`datasetdna/api/feedback.py`), a feedback count in `GET /api/stats`, Flask serving `web/dist` with a router fallback. 13 new API tests.
- UI (assistant): `web/`: home (search, upload of a file or a local sketch, coverage line), result page (summary, family tree, relatives list, "checked, not linked", evidence panel with confidence bar, why this direction, column mapping, feedback), lookup result, map with filters and a table view; every empty, error and low-confidence state. `docs/UI.md`.
- Tests: 22 Vitest unit tests; Playwright: 16 UI tests and 22 axe accessibility tests (every page, light and dark, no serious or critical violation), on fixture servers with no network or bundle. CI has a second job, `web`.
- Two bugs found by the browser tests and fixed: a sibling-by-shared-parent link was shown as "not related" (the model's own pair verdict), and the skip link could not be reached by keyboard on first load (NEGATIVE_RESULTS).
- **Exit gate:** Playwright tests pass and accessibility checks are done. Screenshots for the owner's review: `docs/screenshots/` (9 images).
- **Phase 10 approved by the owner (2026-12-25, D-075).**

## Phase 11: hardening (branch `Caesar/phase-11-hardening`), approved 2026-12-26 (D-079)
- Plan approved 2026-12-25 (D-076). No owner loop: every Phase 11 file is an assistant file. Downloads: a hard stop at 2.2 GB (the owner raised it from about 1.2 GB before any download, after the assistant corrected its UCI estimate).
- `make reproduce` (`eval/reproduce_all.py`): measures the downloads first, then rebuilds Phases 1 to 7 in resumable stages from a fresh clone and compares every tracked file with git. The Phase 8 crawl results and the two registry summaries are listed as not reproduced (D-076). A byte ledger shared by every process stops downloads at the budget.
- Docker: `Dockerfile`, `compose.yaml`, `.dockerignore`. Waitress, non-root, read-only, health check, port on 127.0.0.1 only. Built and checked in this container (healthy, UI served, uid 10001, read-only filesystem), and in CI's `docker` job.
- Fixed while hardening: `datasetdna serve` crashed on an install without dev tools (it reached the bundle path through an evaluation script that imports `rapidfuzz`); a bundle with a wrong hash crashed the server instead of meaning "no model"; urllib would also open `file://` URLs. D-077 defaults: deployment salt, 127.0.0.1, a lookup rate limit of 10 a minute.
- CI: a lint job; tests on Ubuntu, Windows and macOS; an `audit` job (pip-audit, npm audit); a `docker` job; the existing `web` job.
- Audit, coverage and performance: `eval/phase11_security_audit.py`, `eval/phase11_coverage.py` (`make test-cov`), `eval/phase11_performance.py`. Docs: `docs/ARCHITECTURE.md`, `docs/SECURITY.md`.
- **Fresh-clone rebuild (exit gate met, 2026-12-26):** in a clean clone with empty caches, `make reproduce` ends "reproduced: every result that can be rebuilt matches the committed one" (`results/phase11_reproduce.json`). Of 46 results: 33 identical, 3 identical on the committed Phase 3 inputs, 3 identical apart from the bundle commit stamp, 2 apart from later skip reporting, 1 apart from a known hand edit, 1 by its rerun check, 7 not reproduced by design (D-076, D-078). All 17 benchmark manifest files identical. Downloaded 1,651,641,032 bytes against the 2.2 GB stop.
- **Coverage** (`results/phase11_coverage.json`, one commit): 80.57% without data caches, as on CI (exit 0; floor 80); 80.78% with local caches (exit 1: the golden false friend C, left failing on purpose).
- **Performance** (`results/phase11_performance.json`; 4 CPUs, 16.9 GB; in-process Flask test client): on the 96-table crawl index every read endpoint has p95 under 3 ms, lookup by sketch p95 84.71 ms and by file 109.25 ms. `GET /api/graph` p95 is 187.67 ms at 1,000 synthetic tables and 1,066.32 ms at 10,000 (92,307 scored pairs). Building the 10,000-table index took 730.9 s to sketch and 252.7 s to score. Fingerprinting runs at 10,006 rows/s (100,000 rows by 10 columns).
- **Security audit** (`results/phase11_security_audit.json`): all 7 checks pass (Python and web dependencies, tracked data, large files, secrets over 252 commits, privacy tests 15 passed, crawl index). 23 ruff security findings: 21 in assistant files (explained in `docs/SECURITY.md`), 2 in owner files (`table_sketch.py:183` assert, `train.py:352` pickle load), reported to the owner, not changed.
- **`make demo` from the fresh clone:** after the rebuild, the clone's tracked files were restored and `make demo` built the UI and served the golden example: `/api/health` reported the model loaded and 3 tables indexed, and `/` served the UI.

## Phase 12: write-up and release (branch `Caesar/phase-12-release`), approved 2026-12-26 (D-084); `main` created from it; the v1.0 tag is pushed by the owner (the session could not push tags)
- Plan approved 2026-12-26 (D-081). D-082: the release package includes OpenML "Public" tables (owner, overriding D-018 for the release only). D-083: what the AI_USAGE test checks.
- **Exit gate check:** `eval/trace_numbers.py` (`make trace`) and `tests/unit/test_trace_numbers.py`: every measured number in `README.md`, `docs/WRITEUP.md` and `docs/CLAIMS.md` sits beside a `results/` link and matches it. Result: 0 untraced numbers.
- **README** rewritten: the problem, outputs, quick start, the ten layers, traced results tables for Phases 3 to 8 and 11, related work from verified sources, limits, who wrote what.
- **`AI_USAGE.md`**, generated by `eval/ai_usage.py` (`make ai-usage`): every commit and every current line of the 19 OWNER files is by the owner.
- **`docs/CLAIMS.md`:** a drafted ledger of claims, each with evidence and authorship; waits for the owner's review.
- **`docs/WRITEUP.md`:** a short-paper draft from committed results, marked as an assistant draft for the owner to rewrite.
- **Release package** (`eval/build_release.py`, `make release`; `results/phase12_release.json`): 27 files, 354,095,961 bytes, 4,690 sketches. Checks pass: no raw data files, only expected metadata keys, under GitHub's asset limit. Checksums committed in `release/MANIFEST.sha256`; the package itself is gitignored and attached to the GitHub release by the owner.

## After v1.0: the read-only live demo (branch `Caesar/pages-demo`, D-086)
- `eval/export_demo.py` (`make demo-data`): 496 files, 269,203 bytes, from the 96-table crawl index. Tests: `tests/unit/test_export_demo.py`.
- Static mode in the UI (`VITE_DEMO=1`, `make demo-build`): `StaticApi` in `web/src/api.ts`, a banner, hash routing, upload and feedback off. Tests: `web/src/staticApi.test.ts`, `web/e2e-demo/demo.spec.ts` (Playwright with axe).
- Deploy: `.github/workflows/pages.yml`. The owner turns on Pages (Source: GitHub Actions) and adds the link to the repo's About box.
- 2026-12-26: the owner's rewritten `docs/WRITEUP.md` committed; `docs/CLAIMS.md` removed (D-087). `make trace`: 0 untraced numbers.
