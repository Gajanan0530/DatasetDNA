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
