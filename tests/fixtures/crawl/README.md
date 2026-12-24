Recorded hub responses for the Phase 8 crawler tests (metadata only, no table data), fetched
2026-12-24 and trimmed to the fields the crawler reads:

- `openml_list_0_3.json`: `GET https://www.openml.org/api/v1/json/data/list/limit/3/offset/0/status/active`,
  qualities cut to NumberOfInstances and NumberOfFeatures.
- `openml_data_3.json`: `GET https://www.openml.org/api/v1/json/data/3`, cut to the fields read.
- `uci_list_3.json`: `GET https://archive.ics.uci.edu/api/datasets/list?filter=python`, first 3 entries.
- `uci_dataset_53.json`: `GET https://archive.ics.uci.edu/api/dataset?id=53`, cut to the fields read.
- `pmlb_summary_tsv.txt`: header and 3 rows of PMLB's `pmlb/all_summary_stats.tsv`.
- `pmlb_*_metadata.yaml`: the first lines of two datasets' `metadata.yaml` (reviewer line removed).
- `pmlb_adult_pointer.txt`: the git LFS pointer GitHub serves for `datasets/adult/adult.tsv.gz`.
