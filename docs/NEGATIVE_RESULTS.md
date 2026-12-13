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
