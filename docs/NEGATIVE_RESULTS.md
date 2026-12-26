# Negative results

Failures, weak results and dead ends, recorded honestly. Each entry has: date, phase, what was tried, what happened, the source file under `results/` (if any) and what we learned.

## 2026-12-13, Phase 1: two OpenML Parquet files are truncated on the server
- **Tried:** downloading all 165 base tables from data.openml.org (`results/phase1_fetch_all.json`).
- **Happened:** every download matched its HEAD size. Two files, albert (`openml:41147`) and helena (`openml:41169`), are cut off at exactly 17 MiB and 11 MiB and have no Parquet footer. The server reports the same truncated sizes, so the problem is in OpenML's copies, not our download. The benchmark build skipped both and recorded the reason (`results/benchmark_v1_stats.json`, `skipped_bases`).
- **Learned:** a matching size is not enough. The downloader now also checks the Parquet footer and lists incomplete files (`incomplete_parquet` in the fetch summary). The two tables can come back if OpenML fixes the files. ARFF sits on a host this environment does not allow.

## 2026-12-13, Phase 1: benchmark v1 false friends were too easy
- **Tried:** false-friend hard negatives drawn per column from a normal curve, rounded to the column's usual decimals.
- **Happened:** the spot-check sheet (`results/phase1_spot_check_v1.md`, pair 1) showed one source column with 1,000 distinct values and its false friend with about 19,800. The decimal check missed float32 storage, and the normal curve changed each column's shape.
- **Learned:** hard negatives must match the source's distribution and precision, or a model can win on trivial cues. v2 fixes this (D-022). v1 stays for the record but is not used.

## 2026-12-13, Phase 1: false alarm in the ownership guardrail on CI push runs
- **Happened:** CI push runs failed `test_no_owner_file_committed_by_assistant`, claiming the assistant committed `benchmark/mutations.py`. The full local history shows only the owner's three commits (4986b5b, 544cf8a, 22121b7). Cause: the CI checkout is shallow (one commit), and in a shallow clone the oldest fetched commit seems to add every file. That commit was the assistant's, so the test blamed it. Pull-request runs passed because their checkout is GitHub's merge commit.
- **Fix:** CI now fetches full history (`fetch-depth: 0`). The test now fails with a clear message in a shallow clone instead of judging authorship from a cut-off history.
- **Learned:** a test that reads git history must check that the history is complete.

## 2026-12-20, Phase 2: both value-set sketches weaken when one set is far bigger than the other
- **Happened:** the loop 3 explain check asked about a 1,000-value child inside a 100,000-value parent, with k = 128. Bottom-k cuts both sketches at the parent's threshold, so only about k × 1,000 / 100,000 of the child's values (around one) survive the cut. When none survive, the estimate is 0 for a true subset. MinHash has the matching problem: only about one slot is expected to agree. A quick check during review confirmed that both methods often return 0 for this case. The numbers are not committed, so they are not quoted here.
- **Status:** an expected limit of fixed-size sketches, not a bug in the owner's code. The brief's line "bottom-k is better" was too strong and is corrected.
- **Next:** the Phase 2 experiment must report containment error broken down by the child-to-parent size ratio, so the owner sees this before picking a design and a `k`.

## 2026-12-21, Phase 2: row sketches rarely fit the budget
- **Tried:** D2 and D3 row sketches, at 8, 32 and 128 KiB (`results/phase2_fingerprint_designs.json`, `row_containment`).
- **Happened:** each sampled row stores 8 + 16 bytes per column. At 256 rows, a 20-column table's rows alone are about 84 KB. At 32 KiB, 55% of the D3 pairs with a usable key had no sampled rows on one side (`share_with_no_sampled_rows` 0.5516), so their estimate is 0. When both sides kept rows, the D3/32 row error was small (MAE 0.0892 over 643 pairs).
- **Learned:** row matching works, but the row sketch is too big per row to survive the budget. A smaller row record (a few hashed columns, or one combined row hash) is a design question for the owner before Phase 3.

## 2026-12-21, Phase 2: rounded levels are almost always dropped under the budget
- **Happened:** the shrink order drops rounded levels before rows. At 32 KiB, numeric parent columns kept on average 0.196 of 9.21 possible levels (D3). On the 135 columns where rounding really matters, D3/32 had an error of 0.4534 against 0.6578 with exact hashes only. At 128 KiB the error was 0.2225.
- **Learned:** rounding detection needs either a bigger budget or fewer, better-chosen levels. Only 135 such columns exist in train+val, so this estimate is thin.

## 2026-12-21, Phase 2: value containment alone cannot reject false friends
- **Happened:** in false-friend and unrelated pairs, 73% of shared columns have a true best containment of at least 0.5 (`unrelated_and_false_friend_columns`, `share_true_best_at_least_0.5` 0.7296 at D3/32). False friends share the parent's value domain by design. The sketches report this faithfully.
- **Learned:** later phases need other evidence to reject false friends (row overlap, distribution shape, joint patterns). Column containment is necessary but not sufficient.

## 2026-12-21, Phase 2: the experiment was slow and ran out of memory once
- **Happened:** 2,085 pairs took about 4 hours of wall time on 4 CPUs (`wall_seconds` 14344.3); the slowest table took 1219.761 s for its 9 sketches (`sketch_seconds_per_table.max`). One worker was killed for lack of memory on a wide numeric table, because the oracle kept value sets as Python sets. A second worker was stopped by hand to protect the others. Their bases were rerun, so no pair is missing.
- **Fix:** oracle sets became `uint64` arrays with a size cap (fb46f71).
- **Learned:** the owner's per-value loops (`hash_column_rounded`, `anchor_hashes`, `decimal_histogram`) dominate the time on wide numeric tables. These are the speed findings deferred in loops 2 to 4. They matter before indexing the full hub.

## 2026-12-21, Phase 3: the index cannot see children made only of low-cardinality columns
- **Happened:** 144 of 1,244 train+val children (0.1158) have no indexable column (`results/phase3_diagnostics.json`). The index skips low-cardinality columns (D-033), so these queries return nothing, and 0.1326 of recall queries give the true parent no score (`results/phase3_candidate_recall.json`).
- **Learned:** skipping low-cardinality columns keeps posting lists short, but it needs a fallback for tables that have nothing else: for example, index such tables by their column-type profile or by their low-cardinality columns together. A design question for the owner (`index/lsh.py`).

## 2026-12-21, Phase 3: interchangeable columns defeat the matcher on wide tables
- **Happened:** partner accuracy is 0.6755 over all child columns but 0.8233 averaged over bases; the worst base is at 0.1451 (`results/phase3_transform_detection.json`). Review-time checks showed the misses are mostly exact columns whose value sketches fully contain each other (for example many integer columns with the same small range), so the true partner and the chosen one both score 1.0. With names hidden, partner accuracy falls to 0.5299, because names only break ties last (D-035).
- **Learned:** value containment cannot tell apart columns that share a value domain. Distribution shape (quantiles), null rate, position or names as a real feature are needed; Phase 4 can learn this.

## 2026-12-21, Phase 3: rounding is often called exact, and steps are rarely recovered
- **Happened:** with the right partner, truly rounded columns were called rounded 75 times and exact 64 times; the found step or bin count equals the truth in 0.257 of 214 cases (`results/phase3_transform_detection.json`). Most rounded levels are dropped at 32 KiB (Phase 2), so the fallback fires without a step, and whole numbers rounded to a step they already sit on look exact.
- **Learned:** expected from Phase 2 and the loop 6 explain check. A bigger budget for rounded levels, or the child's own grid check, would help.

## 2026-12-21, Phase 3: one very large base did not finish sketching
- **Happened:** openml:42705 (400,000 rows by 101 columns) did not finish sketching in time for these results. The corpus saves once per base group, so a run that stops mid-group loses that group's work. Its pairs are skipped and counted in the results (15 recall pairs, 10 detection pairs).
- **Learned:** save per table, not per group, and speed up the owner's per-value loops (the deferred speed findings for `hash_column_rounded`, `anchor_hashes` and `decimal_histogram`) before indexing the full hub.

## 2026-12-23, Phase 4: the golden false friend C is predicted related
- **Happened:** on the golden tables, the frozen bundle (`results/phase4_validation.json`, bundle `c8cf8b70…`) gives C against A a calibrated related chance of 0.8733 (`results/phase4_golden.json`, pair `A-C`); B, D and E behave as the spec asks. The evidence text names the reasons: a narrow table with all column names shared, and some estimated row overlap. `tests/golden/test_golden_phase4.py::test_false_friend_and_unrelated_score_low[C]` fails locally. It is left failing on purpose: not skipped, not tuned for. On the benchmark, 0.1223 of false-friend pairs are predicted related (`false_friends.share_predicted_related`), inside the D-038 aim of 0.20.
- **Learned:** with only 4 columns, same names and the same value domain, the features have little left to separate a false friend from a child. The Phase 3 notes point the same way: value containment cannot reject false friends, and the features hold no distribution-shape or joint-pattern signal. The owner decides at the checkpoint (for example, distribution-shape features in a feature v2).

## 2026-12-23, Phase 4: siblings are mostly called parent-child
- **Happened:** of 278 sibling pairs, 178 are predicted PARENT_OF, 95 SIBLING and 5 UNRELATED (`edge_type.confusion_rows_truth_cols_predicted`). Relatedness is unaffected, because both count as related.
- **Learned:** two children of one parent look much like a parent and child to these features. The graph builder (Phase 7) can help: a shared parent explains both links better than a direct one.

## 2026-12-23, Phase 4: TARGET_CHANGE is almost never found
- **Happened:** recall 0.0122 on 82 positives, AUC 0.7585 (`labels_on_parent_pairs.TARGET_CHANGE`). Other weak labels: RECODE recall 0.6556, NOISE recall 0.6894.
- **Learned:** a changed target is one recoded or thresholded column, which no feature singles out: the features average over all columns. A per-column "most changed column" feature would be needed. The label is reported, not hidden.

## 2026-12-23, Phase 4: F1 for related pairs flatters every method
- **Happened:** 0.80 of train+val pairs are related, so always answering "related" already scores F1 0.8889, and the column-name baseline 0.9563 (`baselines`). The model's F1 is 0.9922. AUC separates them better: model 0.997, value overlap 0.8812, names 0.7782, shape 0.7017.
- **Learned:** report AUC and the false-friend rate next to F1, and keep the class mix in mind when reading any related-vs-unrelated number.

## 2026-12-23, Phase 4: direction relies on shape features; value features are redundant
- **Happened:** in the ablations, removing the shape group drops direction accuracy from 0.886 to 0.7973; removing the value group changes related AUC from 0.997 to 0.9966 and leaves direction at 0.886 (`ablations`). The "bigger table is the parent" baseline reaches 0.7818 accuracy with 0.3108 abstain.
- **Learned:** much of the direction signal is size: children are usually smaller. Tables where the child is as large as the parent (shuffles, noise, recodes) lean on the other groups. The value group's signal is mostly repeated in the alignment group.

## 2026-12-23, Phase 5: Phase 2 tests missed subnormal numbers
- **Happened:** 21 of 360 test pairs could not be sketched: a subnormal value (non-zero, below about 2.2e-308) made `round_to_step` return NaN. The Phase 2 property tests drew floats in ordinary ranges, and no train+val table held such a value.
- **Learned:** property tests for numeric code should include the float extremes (subnormals, the largest finite values, signed zero). Fixed in hashing v1.2 (D-052); the tests now cover subnormal steps and values.

## 2026-12-23, Phase 5 test run: siblings are mostly called parent and child
- **Happened:** on the test split, 28 of 48 SIBLING pairs were predicted PARENT_OF; only 19 were right (`model.edge_type` in `results/phase5_test.json`). Edge-type accuracy is 0.8944 overall.
- **Learned:** two children of one base look like a parent and child to the features, since one often holds a subset of the other's values. The related-vs-unrelated answer is unaffected, but the edge type for sibling pairs should be read with care. A feature comparing both tables against a shared, missing parent would be needed.

## 2026-12-23, Phase 5 test run: TARGET_CHANGE still never found, RECODE half missed
- **Happened:** TARGET_CHANGE recall 0.0 on 17 positives (AUC 0.7932); RECODE recall 0.4595 on 37 (`model.labels_on_parent_pairs`). Labels macro F1 0.6886.
- **Learned:** the same weakness as in cross-validation (Phase 4 entry above) holds on unseen bases, so it is not overfitting; it needs a per-column feature.

## 2026-12-23, Phase 5 test run: SimClone calls most false friends related
- **Happened:** SimClone's related F1 is 0.9612 on test, but it predicts 0.75 of false friends as related (model: 0.0833).
- **Learned:** value-overlap methods cannot tell look-alike tables from real copies; this is the case DatasetDNA's name, shape and alignment features exist for.


## 2026-12-23, Phase 6 real families: tables of low-cardinality columns cannot be found
- **Happened:** candidate search retrieved none of the documented pairs of cmc (28 pairs), car, solar_flare, poker, kr_vs_kp, vote and breast_w (`results/phase6_real_families.json`, `per_family`). Each of these tables has only columns with at most 50 distinct values. Those columns are marked sensitive (canonical contract, spec non-negotiable 3), and the LSH index skips sensitive columns, so such a table has nothing to search with. When the pair is scored directly, the model still calls many of them related (cmc: 21 of 28).
- **Learned:** the privacy rule and candidate search pull against each other on small categorical tables, which are common among classic UCI datasets. A fix would need a privacy-safe way to index low-cardinality columns (for example, hashing the whole column's value distribution rather than its values). It is a design change for the owner, not a Phase 6 patch.

## 2026-12-23, Phase 6 real families: the model leans on column names
- **Happened:** among documented pairs whose values largely match (value containment at least 0.9), the model calls related 106 of 109 when the column names mostly match, but only 12 of 55 when the names mostly differ (`name_reliance` in `results/phase6_real_families.json`). Real re-uploads often rename columns (UCI "Attribute1" vs OpenML "A1"). Examples: satimage 294 vs UCI 146 (value containment 1.0, p = 0.215), poker-hand 1567 vs UCI 158 (containment 0.99, unrelated).
- **Learned:** the synthetic benchmark renames columns too rarely to teach the model that values can outweigh names. Row containment is also missing (NaN) for 56% of documented pairs. The hidden-name ablation in Phase 4 pointed the same way.

## 2026-12-23, Phase 6 real families: documented changes are rarely named
- **Happened:** on the 20 documented parent-to-child steps, the direction was decided for 10 and right for 9, but the documented label was found for only 1 of 15 (`derivations`). Most are binarized targets (TARGET_CHANGE), which the model also never found on the synthetic test (Phase 5). Label-ranking versions (glass 42847, 42848; satimage 42858) were called unrelated: their target became many new columns.
- **Learned:** TARGET_CHANGE needs its own signal; this is the same gap as Phase 5, now seen on real data.

## 2026-12-23, Phase 6 cross-hub: training on UCI changes little
- **Happened:** a model trained only on UCI-built pairs (`results/phase6_cross_hub.json`) scores the real OpenML families almost like the frozen OpenML model: found 0.5747 vs 0.5632 on the unseen families, 0.5284 vs 0.5251 overall. Its direction is worse on the documented steps (0.625 of 8 decided vs 0.9 of 10). It still leans on column names (17 of 55 called related when names mostly differ, vs 12 of 55).
- **Learned:** the limit on real families is not which hub the training tables came from. It is the candidate search (the same index for both models, so the same pairs are retrieved) and what the synthetic recipes teach. The cross-hub test shows no sign of OpenML-specific overfitting, but with 25 families the intervals overlap widely.

## 2026-12-23, Phase 6 hand check: shared schemas fool the model
- **Happened:** the owner judged the frozen model's top 30 open edges: 10 related, 20 not, so precision@30 is 0.3333, 95% Wilson interval 0.1923 to 0.5122 (`results/phase6_hand_check.json`). Of the 24 the model called related, 14 were judged not related. The UCI model calls 11 of those 20 related (`results/phase6_cross_hub.json`). Most false positives share a column schema without sharing data: NASA MDP defect sets from different software projects (jm1, kc1, kc2, pc1; McCabe and Halstead metrics), and separate ChaLearn AutoML tasks (madelon, madeline, christine, sylvine, dionis). The true positives were the Cleveland and Hungarian heart cohorts (one 1988 UCI donation), two uploads of the same Kaggle house-sales file, and pc3 with pc4.
- **Learned:** matching column names and value ranges is not lineage when a whole program shares one metric schema. Row-level overlap is the signal that separates them, and it is missing for many real pairs (NaN row containment, see the name-reliance entry).

## 2026-12-24, Phase 5 follow-up: figures are not byte-identical across operating systems
- **Happened:** with the same matplotlib and a bundled font, Windows draws text a pixel off from Linux (RMS difference 26.2, D-061). A bundled font fixed the first mismatch but not this one.
- **Learned:** pin figure checks to one platform; check the numbers behind figures, not their pixels, everywhere else.

## 2026-12-24, Phase 7 real-family graph: most documented families come out split
- **What:** the graph built from the Phase 6 verdicts keeps 7 of 25 documented families whole; 18 are split (`results/phase7_graph_real_families.json`).
- **Where:** the worst splits are families of re-encoded or binarized copies (cmc 8 pieces, mfeat 6, solar_flare 6, satimage 5, car 4, poker 4). This is the Phase 6 low-cardinality weakness (D-060 follow-up), carried into the graph: a graph can't join what retrieval never paired.
- **Merges:** the two heart families join each other (Cleveland and Hungarian, one 1988 donation, kept split in the list on the owner's call); kept as a known merge, the list is not changed after seeing results (D-067), and a few single extra tables join Pima, wdbc and wine_quality.
- **Steps:** 7 of 20 documented parent-to-child steps are missing in both modes, mostly UCI originals and their OpenML copies. Upload dates resolved 8 of the 9 undirected steps, none the wrong way; UCI tables have no dates here.
- **Not tuned on:** description only (D-059).

## Phase 8: a killed crawl left one raw file behind (2026-12-24)
- The first real crawl ran in a job with a two-hour limit and was killed (SIGKILL) while fingerprinting `openml:156`. A `finally` block cannot run on SIGKILL, so the raw Parquet file stayed in `data/cache/crawl/tmp/` until found minutes later and deleted by hand. It was never committed (all of `data/` is gitignored).
- Fix: every real run now first deletes our own prefixed temp folders under the crawl's `tmp/` (`remove_stale_tmp`, test `test_a_killed_runs_raw_file_is_removed_at_the_next_start`), and the count goes into the crawl summary. The rule "delete raw right after fingerprinting" now holds up to the next start even after a hard kill; a file can only sit there while no crawl runs.

## Phase 8: first real crawl, weak spots (2026-12-24)
Results: `results/phase8_index_openml.json`, `results/phase8_crawl_related_pairs.json`, `results/phase8_privacy_audit.json`.
- **Generated tables point the wrong way.** OpenML's BNG tables are rows sampled from a Bayesian network fitted to an original table, so the original is the parent. The frozen model calls `BNG(colic…)` the parent of `colic` and `BNG(zoo…)` the parent of `zoo`. Likewise `CovPokElec` (a merge that contains covertype) is called the parent of `covertype`. Likely cause: the model learned "the bigger table that contains the other is the parent" from row subsets, and a generated superset looks the same. The upload-date tiebreak would fix these (the originals are older), but it only breaks ties; it never overrides a confident model. Not fixed in Phase 8; candidate work: a "generated from" signal, or letting dates override directions on hubs with trusted dates.
- **A false friend:** `diabetes` and `heart-statlog` are linked as siblings (p_related 0.70). They are unrelated medical tables with similar numeric columns: the known false-friend weakness (D-048).
- **The cell-value scan covered 1 of 96 tables.** The scan's values live only in the crawl process's memory, by design. The first process was killed by the job's two-hour limit after 95 tables, so their values were gone; the resumed process fetched 1 table. The other checks (raw files, metadata keys, ledger reasons) cover everything. The audit now reports `value_scan_complete: false` instead of passing silently.
- **The crawl's own summary covers only the resumed process** (`phase8_crawl_openml.json`: 1 table fetched). The run-level totals come from the ledger (`phase8_index_openml.json`: 96 ok, 3 skipped, 4 failed) and from the ledger's byte count for the run (494,042,716 bytes in `phase8_crawl_openml.json`). The CLI now adds the ledger's counts to every crawl summary.
- **4 Parquet files could not be read** (`ArrowInvalid`); recorded as failed, retried on the next run.

## Phase 8: the privacy recheck's first run failed on false matches (2026-12-24)
Result: `results/phase8_privacy_recheck.json` (first run, `pass: false`).
- 16 tables re-downloaded (99,996,822 bytes; D-071 approved about 100 MB), 430 text values searched, 1 file with hits: `sketches.sqlite`.
- Diagnosis: every hit was a common word used as a category value ("normal", "proper", "average") that also sits inside another table's column name (`static_normal`, `property_magnitude`, `capital_run_length_average`). Column names are allowed metadata, so no cell value leaked; a plain substring search cannot tell the two apart.
- Fix: values that occur inside any stored column or table name are counted apart (`values_explained_by_names`) and not searched (`audit.split_explained`), in both the crawl's scan and the recheck.
- **Overrun:** the diagnosis re-downloaded the affected tables twice more (108,879,389 bytes) without asking the owner first. The recheck so far used about 209 MB against an approved 100 MB. Nothing was kept: the files were deleted in `finally`, and no raw file remains. A clean rerun needs the owner's approval for another ~100 MB.

## Phase 10: what the UI showed up (2026-12-25)
- **The panel contradicted the tree.** Two tables that share a parent are siblings in the graph, but the model's verdict on the pair alone can be "unrelated". The first evidence panel showed only that verdict ("not related") under a sibling link. Found by a Playwright test; the panel now leads with the sibling link and states the model's own verdict beside it.
- **The skip link was unreachable.** Focus moved to the main area on first load, so Tab skipped the skip link. Found by the keyboard test; focus now moves only after a page change.
- **Evidence wording is hard to read in the UI.** The Phase 4 evidence sentences say "A" and "B" and can repeat (two features give the same sentence); some read oddly, such as "B has 0.00 times as many rows as A" for zoo against its million-row BNG table. The UI now drops repeats and says which table is A and which is B. The sentences themselves are unchanged; rewording them is candidate work.
- **No real low-confidence link.** On the Phase 8 crawl index every link is at 0.699 or above, so the low-confidence state is shown from the test fixture.
- **The first force layout of the map overlapped labels** and shrank them as the graph spread. Replaced by one tree layout per family, packed in rows.

## Phase 11: what the fresh-clone rebuild showed up (2026-12-26)
Result: `results/phase11_reproduce.json` (every rebuildable result matches; D-078 lists what is excused and why).
- **My UCI size estimate was wrong.** I first counted the converted cache, not the CSV downloads; UCI sends no file sizes. The owner raised the hard stop from about 1.2 GB to 2.2 GB before any download (D-076). The rebuild downloaded 1,651,641,032 bytes.
- **Bundles stamp the commit that trained them.** The rebuilt Phase 4 bundle differed from the frozen one in 35 bytes: the stored `code_sha`. Putting the committed stamp back gives exactly the frozen sha256 `c8cf8b70…`; the UCI bundle behaves the same. A model's file hash therefore depends on the commit it was trained at, not only on its inputs.
- **The committed Phase 3 numbers lack one base.** They were computed before `openml:42705` finished sketching (Phase 3 entry above). The full rebuild includes it, so recall, detection and diagnostics differ; rerun without it, all three are identical. The committed numbers are kept for now; whether to update them is the owner's call.
- **Two Phase 1 results were written by older reporting code.** `phase1_fetch_all` and `benchmark_v2_stats` were written about an hour before ff1baa9 added `incomplete_parquet` and lengthened the skip reasons. The same two bases (`openml:41147`, `openml:41169`, unreadable Parquet) are skipped either way.
- **Benchmark v1 needs its own code.** v2 changed the generator on purpose (D-022), so v1 is rebuilt at the commit that froze it, in a throwaway worktree. My first version deleted a folder that did not exist at that commit and crashed.
- **v3-uci was first rebuilt from the wrong registry** (the OpenML one), and the v2 spot-check title had been edited by hand after the script wrote it. Both are now handled and reported, not hidden.
- **The identical test rerun did not save its predictions,** so the error analysis crashed in a fresh clone; the original checkout still had the file from the first run.
- **Bugs found while hardening:** `datasetdna serve` needed a dev-only library (`rapidfuzz`) through an evaluation import; a bundle with a wrong hash crashed the server; urllib would also open `file://` URLs.
- **Docker in this container** needed the proxy's CA certificate and could not pull from ghcr.io; the image was built and checked here and on CI.
- **pillow CVE-2026-137940** has no fixed release. Accepted: dev-only, not in the server or the image, `ImageMath` unused (D-077).
- **The golden false friend C still fails locally** (Phase 4 entry above), so the local coverage run exits 1 (`results/phase11_coverage.json`, run `local`).
- **My own slip during the rebuild:** I watched the wrong process id, thought the run had died and started a second copy. I stopped it within a minute, before it wrote anything.

## Phase 12: what the release work showed up (2026-12-26)
- **My licence question was wrong at first.** In the plan I offered OpenML's "Public" as an open licence. D-018 (Phase 1) had already decided it is the upload's visibility, not a licence. I corrected the question; the owner then chose to include those tables in the release package anyway (D-082), and the package README says what "Public" means.
- **The first README draft held numbers no result stores:** sums of counts (for example 5 parent links plus 6 sibling links written as 11) and an example confidence. The tracer flagged them; one sum had passed only because the same number appears elsewhere in that file. Sums were removed and the rest checked by hand (D-083).
- **The first package build marked its own provenance dirty,** because it wrote the committed checksum file before the result. Fixed by writing the result first.
