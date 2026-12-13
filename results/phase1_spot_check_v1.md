<!-- provenance: git_sha=437c52cfe0e04551b1fd84e6af09ad16eb4bc65e git_dirty=False seed=20260101 created_utc=2026-12-13T15:07:19+00:00 -->
# Phase 1 spot check: 30 benchmark pairs

For each pair, check that the **edge** and **labels** fit the steps and the two
column summaries. Tick the box if it fits, or write what is wrong. Column summaries
show names, dtypes, missing counts and distinct counts only, never cell values.

## 1. `false_friend-503083625094` (train)

- Kind: **false_friend**. Edge: **UNRELATED**. Labels: **-**
- A: numerai28.6 (`openml:23517`), 19999 rows x 22 cols. Recipe: sample_rows({'frac': 0.207641})
- B: numerai28.6 (`openml:23517`), 19999 rows x 22 cols. Recipe: sample_rows({'frac': 0.207641}) -> synthesize_like (independent values, same schema)

| A column | dtype | missing | distinct |
|---|---|---|---|
| `attribute_0` | float64 | 0 | 1000 |
| `attribute_1` | float64 | 0 | 1000 |
| `attribute_2` | float64 | 0 | 1000 |
| `attribute_3` | float64 | 0 | 1000 |
| `attribute_4` | float64 | 0 | 1000 |
| `attribute_5` | float64 | 0 | 1000 |
| `attribute_6` | float64 | 0 | 1000 |
| `attribute_7` | float64 | 0 | 1000 |
| `attribute_8` | float64 | 0 | 1000 |
| `attribute_9` | float64 | 0 | 1000 |
| `attribute_10` | float64 | 0 | 1001 |
| `attribute_11` | float64 | 0 | 1000 |
| `attribute_12` | float64 | 0 | 1000 |
| `attribute_13` | float64 | 0 | 1001 |
| `attribute_14` | float64 | 0 | 1000 |
| ... 7 more columns | | | |

| B column | dtype | missing | distinct |
|---|---|---|---|
| `attribute_0` | float64 | 0 | 19833 |
| `attribute_1` | float64 | 0 | 19797 |
| `attribute_2` | float64 | 0 | 19825 |
| `attribute_3` | float64 | 0 | 19813 |
| `attribute_4` | float64 | 0 | 19806 |
| `attribute_5` | float64 | 0 | 19819 |
| `attribute_6` | float64 | 0 | 19799 |
| `attribute_7` | float64 | 0 | 19803 |
| `attribute_8` | float64 | 0 | 19810 |
| `attribute_9` | float64 | 0 | 19785 |
| `attribute_10` | float64 | 0 | 19791 |
| `attribute_11` | float64 | 0 | 19807 |
| `attribute_12` | float64 | 0 | 19823 |
| `attribute_13` | float64 | 0 | 19770 |
| `attribute_14` | float64 | 0 | 19806 |
| ... 7 more columns | | | |

- [ ] Edge and labels look right. Notes:

## 2. `grandparent-511363466226` (train)

- Kind: **grandparent**. Edge: **PARENT_OF**. Labels: **NOISE, NUMERIC_TRANSFORM**
- A: sarcos (`openml:44976`), 19999 rows x 28 cols. Recipe: sample_rows({'frac': 0.408722})
- B: sarcos (`openml:44976`), 19999 rows x 28 cols. Recipe: sample_rows({'frac': 0.408722}) -> scale_numeric({'column': 'V27', 'factor': 0.001}) -> add_gaussian_noise({'column': 'V23', 'rel_scale': 0.0848})

| A column | dtype | missing | distinct |
|---|---|---|---|
| `V1` | float64 | 0 | 17080 |
| `V2` | float64 | 0 | 14202 |
| `V3` | float64 | 0 | 14649 |
| `V4` | float64 | 0 | 16676 |
| `V5` | float64 | 0 | 13864 |
| `V6` | float64 | 0 | 2604 |
| `V7` | float64 | 0 | 2641 |
| `V8` | float64 | 0 | 19164 |
| `V9` | float64 | 0 | 18771 |
| `V10` | float64 | 0 | 19145 |
| `V11` | float64 | 0 | 19229 |
| `V12` | float64 | 0 | 19011 |
| `V13` | float64 | 0 | 18847 |
| `V14` | float64 | 0 | 19200 |
| `V15` | float64 | 0 | 19271 |
| ... 13 more columns | | | |

| B column | dtype | missing | distinct |
|---|---|---|---|
| `V1` | float64 | 0 | 17080 |
| `V2` | float64 | 0 | 14202 |
| `V3` | float64 | 0 | 14649 |
| `V4` | float64 | 0 | 16676 |
| `V5` | float64 | 0 | 13864 |
| `V6` | float64 | 0 | 2604 |
| `V7` | float64 | 0 | 2641 |
| `V8` | float64 | 0 | 19164 |
| `V9` | float64 | 0 | 18771 |
| `V10` | float64 | 0 | 19145 |
| `V11` | float64 | 0 | 19229 |
| `V12` | float64 | 0 | 19011 |
| `V13` | float64 | 0 | 18847 |
| `V14` | float64 | 0 | 19200 |
| `V15` | float64 | 0 | 19271 |
| ... 13 more columns | | | |

- [ ] Edge and labels look right. Notes:

## 3. `merge-884978349353` (train)

- Kind: **merge**. Edge: **PARENT_OF**. Labels: **MERGE**
- A: ozone-level-8hr (`openml:1487`), 1709 rows x 73 cols. Recipe: split_rows(test_frac=0.3259) -> train
- B: ozone-level-8hr (`openml:1487`), 2534 rows x 73 cols. Recipe: concat_rows of split_rows(test_frac=0.3259) -> train + split_rows(test_frac=0.3259) -> test

| A column | dtype | missing | distinct |
|---|---|---|---|
| `V1` | float64 | 0 | 66 |
| `V2` | float64 | 0 | 64 |
| `V3` | float64 | 0 | 64 |
| `V4` | float64 | 0 | 59 |
| `V5` | float64 | 0 | 62 |
| `V6` | float64 | 0 | 61 |
| `V7` | float64 | 0 | 62 |
| `V8` | float64 | 0 | 63 |
| `V9` | float64 | 0 | 67 |
| `V10` | float64 | 0 | 71 |
| `V11` | float64 | 0 | 74 |
| `V12` | float64 | 0 | 77 |
| `V13` | float64 | 0 | 75 |
| `V14` | float64 | 0 | 76 |
| `V15` | float64 | 0 | 75 |
| ... 58 more columns | | | |

| B column | dtype | missing | distinct |
|---|---|---|---|
| `V1` | float64 | 0 | 69 |
| `V2` | float64 | 0 | 71 |
| `V3` | float64 | 0 | 66 |
| `V4` | float64 | 0 | 67 |
| `V5` | float64 | 0 | 65 |
| `V6` | float64 | 0 | 64 |
| `V7` | float64 | 0 | 67 |
| `V8` | float64 | 0 | 68 |
| `V9` | float64 | 0 | 70 |
| `V10` | float64 | 0 | 71 |
| `V11` | float64 | 0 | 77 |
| `V12` | float64 | 0 | 78 |
| `V13` | float64 | 0 | 78 |
| `V14` | float64 | 0 | 79 |
| `V15` | float64 | 0 | 78 |
| ... 58 more columns | | | |

- [ ] Edge and labels look right. Notes:

## 4. `parent_child-402952973217` (train)

- Kind: **parent_child**. Edge: **PARENT_OF**. Labels: **COLUMN_SUBSET, ROW_SUBSET**
- A: concrete_compressive_strength (`openml:44959`), 1030 rows x 9 cols. Recipe: (root, unchanged)
- B: concrete_compressive_strength (`openml:44959`), 315 rows x 8 cols. Recipe: sample_rows({'frac': 0.3065}) -> drop_columns({'columns': ['fly_ash']})

| A column | dtype | missing | distinct |
|---|---|---|---|
| `cement` | float64 | 0 | 280 |
| `blast_furnace_slag` | float64 | 0 | 187 |
| `fly_ash` | float64 | 0 | 163 |
| `water` | float64 | 0 | 205 |
| `superplasticizer` | float64 | 0 | 155 |
| `coarse_aggregate` | float64 | 0 | 284 |
| `fine_aggregate` | float64 | 0 | 304 |
| `age` | float64 | 0 | 14 |
| `strength` | float64 | 0 | 938 |

| B column | dtype | missing | distinct |
|---|---|---|---|
| `cement` | float64 | 0 | 174 |
| `blast_furnace_slag` | float64 | 0 | 106 |
| `water` | float64 | 0 | 131 |
| `superplasticizer` | float64 | 0 | 106 |
| `coarse_aggregate` | float64 | 0 | 163 |
| `fine_aggregate` | float64 | 0 | 174 |
| `age` | float64 | 0 | 11 |
| `strength` | float64 | 0 | 308 |

- [ ] Edge and labels look right. Notes:

## 5. `sibling-258395327019` (val)

- Kind: **sibling**. Edge: **SIBLING**. Labels: **-**
- A: physiochemical_protein (`openml:44963`), 6414 rows x 11 cols. Recipe: sample_rows({'frac': 0.43735}) -> sample_rows({'frac': 0.3207}) -> add_id_column({'name': 'row_id'})
- B: physiochemical_protein (`openml:44963`), 20000 rows x 8 cols. Recipe: sample_rows({'frac': 0.43735}) -> bin_numeric({'column': 'F1', 'n_bins': 4, 'strategy': 'quantile'}) -> drop_columns({'columns': ['F1', 'F2']})

| A column | dtype | missing | distinct |
|---|---|---|---|
| `RMSD` | float64 | 0 | 5003 |
| `F1` | float64 | 0 | 6278 |
| `F2` | float64 | 0 | 6272 |
| `F3` | float64 | 0 | 5561 |
| `F4` | float64 | 0 | 6283 |
| `F5` | float64 | 0 | 6320 |
| `F6` | float64 | 0 | 6249 |
| `F7` | float64 | 0 | 6269 |
| `F8` | float64 | 0 | 307 |
| `F9` | float64 | 0 | 6136 |
| `row_id` | int64 | 0 | 6414 |

| B column | dtype | missing | distinct |
|---|---|---|---|
| `RMSD` | float64 | 0 | 10914 |
| `F3` | float64 | 0 | 12991 |
| `F4` | float64 | 0 | 18811 |
| `F5` | float64 | 0 | 19123 |
| `F6` | float64 | 0 | 18541 |
| `F7` | float64 | 0 | 18648 |
| `F8` | float64 | 0 | 333 |
| `F9` | float64 | 0 | 18058 |

- [ ] Edge and labels look right. Notes:

## 6. `unrelated-607448562486` (val)

- Kind: **unrelated**. Edge: **UNRELATED**. Labels: **-**
- A: Internet-Advertisements (`openml:40978`), 3279 rows x 1559 cols. Recipe: round_numeric({'column': 'aratio', 'step': 1.0}) -> bin_numeric({'column': 'width', 'n_bins': 7, 'strategy': 'quantile'})
- B: mfeat-fourier (`openml:14`), 2000 rows x 77 cols. Recipe: bin_numeric({'column': 'att16', 'n_bins': 10, 'strategy': 'uniform'})

| A column | dtype | missing | distinct |
|---|---|---|---|
| `height` | float64 | 0 | 221 |
| `width` | Int64 | 0 | 6 |
| `aratio` | float64 | 0 | 22 |
| `local` | string | 0 | 2 |
| `url.images.buttons` | string | 0 | 2 |
| `url.likesbooks.com` | string | 0 | 2 |
| `url.www.slake.com` | string | 0 | 2 |
| `url.hydrogeologist` | string | 0 | 2 |
| `url.oso` | string | 0 | 2 |
| `url.media` | string | 0 | 2 |
| `url.peace.images` | string | 0 | 2 |
| `url.blipverts` | string | 0 | 2 |
| `url.tkaine.kats` | string | 0 | 2 |
| `url.labyrinth` | string | 0 | 2 |
| `url.advertising.blipverts` | string | 0 | 2 |
| ... 1544 more columns | | | |

| B column | dtype | missing | distinct |
|---|---|---|---|
| `att1` | float64 | 0 | 1994 |
| `att2` | float64 | 0 | 1994 |
| `att3` | float64 | 0 | 1994 |
| `att4` | float64 | 0 | 1994 |
| `att5` | float64 | 0 | 1994 |
| `att6` | float64 | 0 | 1994 |
| `att7` | float64 | 0 | 1994 |
| `att8` | float64 | 0 | 1994 |
| `att9` | float64 | 0 | 1994 |
| `att10` | float64 | 0 | 1994 |
| `att11` | float64 | 0 | 1994 |
| `att12` | float64 | 0 | 1994 |
| `att13` | float64 | 0 | 1994 |
| `att14` | float64 | 0 | 1994 |
| `att15` | float64 | 0 | 1994 |
| ... 62 more columns | | | |

- [ ] Edge and labels look right. Notes:

## 7. `false_friend-936266214787` (train)

- Kind: **false_friend**. Edge: **UNRELATED**. Labels: **-**
- A: car (`openml:40975`), 1728 rows x 7 cols. Recipe: (root, unchanged)
- B: car (`openml:40975`), 1728 rows x 7 cols. Recipe: synthesize_like (independent values, same schema)

| A column | dtype | missing | distinct |
|---|---|---|---|
| `buying` | string | 0 | 4 |
| `maint` | string | 0 | 4 |
| `doors` | string | 0 | 4 |
| `persons` | string | 0 | 3 |
| `lug_boot` | string | 0 | 3 |
| `safety` | string | 0 | 3 |
| `class` | string | 0 | 4 |

| B column | dtype | missing | distinct |
|---|---|---|---|
| `buying` | string | 0 | 4 |
| `maint` | string | 0 | 4 |
| `doors` | string | 0 | 4 |
| `persons` | string | 0 | 3 |
| `lug_boot` | string | 0 | 3 |
| `safety` | string | 0 | 3 |
| `class` | string | 0 | 4 |

- [ ] Edge and labels look right. Notes:

## 8. `grandparent-876378056349` (train)

- Kind: **grandparent**. Edge: **PARENT_OF**. Labels: **COLUMN_SUBSET, NUMERIC_TRANSFORM**
- A: geographical_origin_of_music (`openml:44965`), 1059 rows x 118 cols. Recipe: (root, unchanged)
- B: geographical_origin_of_music (`openml:44965`), 1059 rows x 115 cols. Recipe: bin_numeric({'column': 'V60', 'n_bins': 8, 'strategy': 'uniform'}) -> drop_columns({'columns': ['V107', 'V40', 'V85']}) -> scale_numeric({'column': 'V34', 'factor': 0.001}) -> standardize({'column': 'V99'})

| A column | dtype | missing | distinct |
|---|---|---|---|
| `V1` | float64 | 0 | 1054 |
| `V2` | float64 | 0 | 1045 |
| `V3` | float64 | 0 | 1055 |
| `V4` | float64 | 0 | 1037 |
| `V5` | float64 | 0 | 1058 |
| `V6` | float64 | 0 | 1059 |
| `V7` | float64 | 0 | 1059 |
| `V8` | float64 | 0 | 1059 |
| `V9` | float64 | 0 | 1059 |
| `V10` | float64 | 0 | 1059 |
| `V11` | float64 | 0 | 1059 |
| `V12` | float64 | 0 | 1059 |
| `V13` | float64 | 0 | 1059 |
| `V14` | float64 | 0 | 1059 |
| `V15` | float64 | 0 | 1059 |
| ... 103 more columns | | | |

| B column | dtype | missing | distinct |
|---|---|---|---|
| `V1` | float64 | 0 | 1054 |
| `V2` | float64 | 0 | 1045 |
| `V3` | float64 | 0 | 1055 |
| `V4` | float64 | 0 | 1037 |
| `V5` | float64 | 0 | 1058 |
| `V6` | float64 | 0 | 1059 |
| `V7` | float64 | 0 | 1059 |
| `V8` | float64 | 0 | 1059 |
| `V9` | float64 | 0 | 1059 |
| `V10` | float64 | 0 | 1059 |
| `V11` | float64 | 0 | 1059 |
| `V12` | float64 | 0 | 1059 |
| `V13` | float64 | 0 | 1059 |
| `V14` | float64 | 0 | 1059 |
| `V15` | float64 | 0 | 1059 |
| ... 100 more columns | | | |

- [ ] Edge and labels look right. Notes:

## 9. `merge-053364857217` (train)

- Kind: **merge**. Edge: **PARENT_OF**. Labels: **MERGE**
- A: first-order-theorem-proving (`openml:1475`), 3772 rows x 52 cols. Recipe: split_rows(test_frac=0.3835) -> train
- B: first-order-theorem-proving (`openml:1475`), 6118 rows x 52 cols. Recipe: concat_rows of split_rows(test_frac=0.3835) -> train + split_rows(test_frac=0.3835) -> test

| A column | dtype | missing | distinct |
|---|---|---|---|
| `V1` | float64 | 0 | 982 |
| `V2` | float64 | 0 | 924 |
| `V3` | float64 | 0 | 886 |
| `V4` | float64 | 0 | 960 |
| `V5` | float64 | 0 | 1074 |
| `V6` | float64 | 0 | 789 |
| `V7` | float64 | 0 | 998 |
| `V8` | float64 | 0 | 44 |
| `V9` | float64 | 0 | 1366 |
| `V10` | float64 | 0 | 25 |
| `V11` | float64 | 0 | 1757 |
| `V12` | float64 | 0 | 192 |
| `V13` | float64 | 0 | 2190 |
| `V14` | float64 | 0 | 81 |
| `V15` | float64 | 0 | 3093 |
| ... 37 more columns | | | |

| B column | dtype | missing | distinct |
|---|---|---|---|
| `V1` | float64 | 0 | 1309 |
| `V2` | float64 | 0 | 1194 |
| `V3` | float64 | 0 | 1148 |
| `V4` | float64 | 0 | 1261 |
| `V5` | float64 | 0 | 1394 |
| `V6` | float64 | 0 | 1030 |
| `V7` | float64 | 0 | 1309 |
| `V8` | float64 | 0 | 49 |
| `V9` | float64 | 0 | 1883 |
| `V10` | float64 | 0 | 29 |
| `V11` | float64 | 0 | 2431 |
| `V12` | float64 | 0 | 219 |
| `V13` | float64 | 0 | 3079 |
| `V14` | float64 | 0 | 82 |
| `V15` | float64 | 0 | 4674 |
| ... 37 more columns | | | |

- [ ] Edge and labels look right. Notes:

## 10. `parent_child-926227511443` (train)

- Kind: **parent_child**. Edge: **PARENT_OF**. Labels: **COLUMN_SUBSET, NOISE, ROW_SUBSET**
- A: grid_stability (`openml:44973`), 10000 rows x 14 cols. Recipe: (root, unchanged)
- B: grid_stability (`openml:44973`), 5870 rows x 11 cols. Recipe: add_gaussian_noise({'column': 'tau1', 'rel_scale': 0.1502}) -> drop_columns({'columns': ['g3', 'p4', 'tau1']}) -> sample_rows({'frac': 0.587})

| A column | dtype | missing | distinct |
|---|---|---|---|
| `tau1` | float64 | 0 | 10000 |
| `tau2` | float64 | 0 | 10000 |
| `tau3` | float64 | 0 | 10000 |
| `tau4` | float64 | 0 | 10000 |
| `p1` | float64 | 0 | 10000 |
| `p2` | float64 | 0 | 10000 |
| `p3` | float64 | 0 | 10000 |
| `p4` | float64 | 0 | 10000 |
| `g1` | float64 | 0 | 10000 |
| `g2` | float64 | 0 | 10000 |
| `g3` | float64 | 0 | 10000 |
| `g4` | float64 | 0 | 10000 |
| `stab` | float64 | 0 | 10000 |
| `stabf` | string | 0 | 2 |

| B column | dtype | missing | distinct |
|---|---|---|---|
| `tau2` | float64 | 0 | 5870 |
| `tau3` | float64 | 0 | 5870 |
| `tau4` | float64 | 0 | 5870 |
| `p1` | float64 | 0 | 5870 |
| `p2` | float64 | 0 | 5870 |
| `p3` | float64 | 0 | 5870 |
| `g1` | float64 | 0 | 5870 |
| `g2` | float64 | 0 | 5870 |
| `g4` | float64 | 0 | 5870 |
| `stab` | float64 | 0 | 5870 |
| `stabf` | string | 0 | 2 |

- [ ] Edge and labels look right. Notes:

## 11. `sibling-584857564477` (train)

- Kind: **sibling**. Edge: **SIBLING**. Labels: **-**
- A: tic-tac-toe (`openml:50`), 785 rows x 10 cols. Recipe: sample_rows({'frac': 0.8204})
- B: tic-tac-toe (`openml:50`), 958 rows x 8 cols. Recipe: drop_columns({'columns': ['middle-middle-square', 'middle-right-square']}) -> recode_categories({'column': 'top-right-square'})

| A column | dtype | missing | distinct |
|---|---|---|---|
| `top-left-square` | string | 0 | 3 |
| `top-middle-square` | string | 0 | 3 |
| `top-right-square` | string | 0 | 3 |
| `middle-left-square` | string | 0 | 3 |
| `middle-middle-square` | string | 0 | 3 |
| `middle-right-square` | string | 0 | 3 |
| `bottom-left-square` | string | 0 | 3 |
| `bottom-middle-square` | string | 0 | 3 |
| `bottom-right-square` | string | 0 | 3 |
| `Class` | string | 0 | 2 |

| B column | dtype | missing | distinct |
|---|---|---|---|
| `top-left-square` | string | 0 | 3 |
| `top-middle-square` | string | 0 | 3 |
| `top-right-square` | string | 0 | 3 |
| `middle-left-square` | string | 0 | 3 |
| `bottom-left-square` | string | 0 | 3 |
| `bottom-middle-square` | string | 0 | 3 |
| `bottom-right-square` | string | 0 | 3 |
| `Class` | string | 0 | 2 |

- [ ] Edge and labels look right. Notes:

## 12. `unrelated-185617243528` (train)

- Kind: **unrelated**. Edge: **UNRELATED**. Labels: **-**
- A: pc1 (`openml:1068`), 714 rows x 22 cols. Recipe: split_rows(test_frac=0.3566) -> train
- B: house_prices_nominal (`openml:42563`), 1460 rows x 79 cols. Recipe: drop_columns({'columns': ['OverallQual', 'SaleCondition']}) -> standardize({'column': 'BsmtHalfBath'})

| A column | dtype | missing | distinct |
|---|---|---|---|
| `loc` | float64 | 0 | 97 |
| `v(g)` | float64 | 0 | 44 |
| `ev(g)` | float64 | 0 | 25 |
| `iv(G)` | float64 | 0 | 27 |
| `N` | float64 | 0 | 256 |
| `V` | float64 | 0 | 545 |
| `L` | float64 | 0 | 43 |
| `D` | float64 | 0 | 452 |
| `I` | float64 | 0 | 568 |
| `E` | float64 | 0 | 604 |
| `B` | float64 | 0 | 111 |
| `T` | float64 | 0 | 602 |
| `lOCode` | float64 | 0 | 100 |
| `lOComment` | uint8 | 0 | 48 |
| `locCodeAndComment` | uint8 | 0 | 21 |
| ... 7 more columns | | | |

| B column | dtype | missing | distinct |
|---|---|---|---|
| `Id` | int64 | 0 | 1460 |
| `MSSubClass` | uint8 | 0 | 15 |
| `MSZoning` | string | 0 | 5 |
| `LotFrontage` | float64 | 259 | 110 |
| `LotArea` | int64 | 0 | 1073 |
| `Street` | string | 0 | 2 |
| `Alley` | string | 1369 | 2 |
| `LotShape` | string | 0 | 4 |
| `LandContour` | string | 0 | 4 |
| `Utilities` | string | 0 | 2 |
| `LotConfig` | string | 0 | 5 |
| `LandSlope` | string | 0 | 3 |
| `Neighborhood` | string | 0 | 25 |
| `Condition1` | string | 0 | 9 |
| `Condition2` | string | 0 | 8 |
| ... 64 more columns | | | |

- [ ] Edge and labels look right. Notes:

## 13. `false_friend-075070704686` (train)

- Kind: **false_friend**. Edge: **UNRELATED**. Labels: **-**
- A: ada (`openml:41156`), 4147 rows x 49 cols. Recipe: (root, unchanged)
- B: ada (`openml:41156`), 4147 rows x 49 cols. Recipe: synthesize_like (independent values, same schema)

| A column | dtype | missing | distinct |
|---|---|---|---|
| `class` | string | 0 | 2 |
| `V1` | uint8 | 0 | 2 |
| `V2` | uint8 | 0 | 2 |
| `V3` | uint8 | 0 | 2 |
| `V4` | float64 | 0 | 330 |
| `V5` | uint8 | 0 | 2 |
| `V6` | uint8 | 0 | 2 |
| `V7` | uint8 | 0 | 2 |
| `V8` | uint8 | 0 | 2 |
| `V9` | uint8 | 0 | 2 |
| `V10` | float64 | 0 | 48 |
| `V11` | uint8 | 0 | 2 |
| `V12` | uint8 | 0 | 2 |
| `V13` | uint8 | 0 | 2 |
| `V14` | uint8 | 0 | 1 |
| ... 34 more columns | | | |

| B column | dtype | missing | distinct |
|---|---|---|---|
| `class` | string | 0 | 2 |
| `V1` | int64 | 0 | 1 |
| `V2` | int64 | 0 | 2 |
| `V3` | int64 | 0 | 2 |
| `V4` | float64 | 0 | 373 |
| `V5` | int64 | 0 | 2 |
| `V6` | int64 | 0 | 2 |
| `V7` | int64 | 0 | 2 |
| `V8` | int64 | 0 | 2 |
| `V9` | int64 | 0 | 2 |
| `V10` | float64 | 0 | 481 |
| `V11` | int64 | 0 | 2 |
| `V12` | int64 | 0 | 2 |
| `V13` | int64 | 0 | 2 |
| `V14` | int64 | 0 | 1 |
| ... 34 more columns | | | |

- [ ] Edge and labels look right. Notes:

## 14. `grandparent-385157562570` (train)

- Kind: **grandparent**. Edge: **PARENT_OF**. Labels: **COLUMN_SUBSET, RECODE**
- A: eucalyptus (`openml:188`), 736 rows x 20 cols. Recipe: (root, unchanged)
- B: eucalyptus (`openml:188`), 736 rows x 16 cols. Recipe: one_hot({'column': 'Locality'}) -> drop_columns({'columns': ['Abbrev', 'Ins_res', 'Locality__0', 'Locality__3', 'Locality__7', 'Rep', 'Surv']}) -> drop_columns({'columns': ['DBH', 'Frosts', 'Locality__5', 'Vig']})

| A column | dtype | missing | distinct |
|---|---|---|---|
| `Abbrev` | string | 0 | 16 |
| `Rep` | uint8 | 0 | 4 |
| `Locality` | string | 0 | 8 |
| `Map_Ref` | string | 0 | 14 |
| `Latitude` | string | 0 | 12 |
| `Altitude` | float64 | 0 | 9 |
| `Rainfall` | float64 | 0 | 10 |
| `Frosts` | float64 | 0 | 2 |
| `Year` | float64 | 0 | 5 |
| `Sp` | string | 0 | 27 |
| `PMCno` | float64 | 7 | 85 |
| `DBH` | float64 | 1 | 603 |
| `Ht` | float64 | 1 | 531 |
| `Surv` | float64 | 94 | 47 |
| `Vig` | float64 | 69 | 33 |
| ... 5 more columns | | | |

| B column | dtype | missing | distinct |
|---|---|---|---|
| `Map_Ref` | string | 0 | 14 |
| `Latitude` | string | 0 | 12 |
| `Altitude` | float64 | 0 | 9 |
| `Rainfall` | float64 | 0 | 10 |
| `Year` | float64 | 0 | 5 |
| `Sp` | string | 0 | 27 |
| `PMCno` | float64 | 7 | 85 |
| `Ht` | float64 | 1 | 531 |
| `Stem_Fm` | float64 | 69 | 26 |
| `Crown_Fm` | float64 | 69 | 29 |
| `Brnch_Fm` | float64 | 69 | 28 |
| `Utility` | string | 0 | 5 |
| `Locality__1` | int64 | 0 | 2 |
| `Locality__2` | int64 | 0 | 2 |
| `Locality__4` | int64 | 0 | 2 |
| ... 1 more columns | | | |

- [ ] Edge and labels look right. Notes:

## 15. `merge-806544416946` (train)

- Kind: **merge**. Edge: **PARENT_OF**. Labels: **MERGE**
- A: micro-mass (`openml:1515`), 324 rows x 1301 cols. Recipe: split_rows(test_frac=0.4337) -> train
- B: micro-mass (`openml:1515`), 571 rows x 1301 cols. Recipe: concat_rows of split_rows(test_frac=0.4337) -> train + split_rows(test_frac=0.4337) -> test

| A column | dtype | missing | distinct |
|---|---|---|---|
| `V1` | uint8 | 0 | 1 |
| `V2` | uint8 | 0 | 1 |
| `V3` | float64 | 0 | 45 |
| `V4` | float64 | 0 | 4 |
| `V5` | float64 | 0 | 5 |
| `V6` | uint8 | 0 | 1 |
| `V7` | float64 | 0 | 49 |
| `V8` | float64 | 0 | 19 |
| `V9` | float64 | 0 | 27 |
| `V10` | float64 | 0 | 11 |
| `V11` | float64 | 0 | 29 |
| `V12` | float64 | 0 | 4 |
| `V13` | float64 | 0 | 74 |
| `V14` | float64 | 0 | 5 |
| `V15` | float64 | 0 | 39 |
| ... 1286 more columns | | | |

| B column | dtype | missing | distinct |
|---|---|---|---|
| `V1` | uint8 | 0 | 1 |
| `V2` | uint8 | 0 | 1 |
| `V3` | float64 | 0 | 87 |
| `V4` | float64 | 0 | 8 |
| `V5` | float64 | 0 | 5 |
| `V6` | uint8 | 0 | 1 |
| `V7` | float64 | 0 | 93 |
| `V8` | float64 | 0 | 45 |
| `V9` | float64 | 0 | 52 |
| `V10` | float64 | 0 | 25 |
| `V11` | float64 | 0 | 55 |
| `V12` | float64 | 0 | 11 |
| `V13` | float64 | 0 | 130 |
| `V14` | float64 | 0 | 12 |
| `V15` | float64 | 0 | 60 |
| ... 1286 more columns | | | |

- [ ] Edge and labels look right. Notes:

## 16. `parent_child-590054154686` (train)

- Kind: **parent_child**. Edge: **PARENT_OF**. Labels: **NUMERIC_TRANSFORM**
- A: space_ga (`openml:45402`), 3107 rows x 7 cols. Recipe: (root, unchanged)
- B: space_ga (`openml:45402`), 3107 rows x 7 cols. Recipe: scale_numeric({'column': 'ycoord', 'factor': 1000.0})

| A column | dtype | missing | distinct |
|---|---|---|---|
| `ln_votes_pop` | float64 | 0 | 3105 |
| `pop` | float64 | 0 | 3001 |
| `education` | float64 | 0 | 2914 |
| `houses` | float64 | 0 | 2832 |
| `income` | float64 | 0 | 3097 |
| `xcoord` | float64 | 0 | 3107 |
| `ycoord` | float64 | 0 | 3106 |

| B column | dtype | missing | distinct |
|---|---|---|---|
| `ln_votes_pop` | float64 | 0 | 3105 |
| `pop` | float64 | 0 | 3001 |
| `education` | float64 | 0 | 2914 |
| `houses` | float64 | 0 | 2832 |
| `income` | float64 | 0 | 3097 |
| `xcoord` | float64 | 0 | 3107 |
| `ycoord` | float64 | 0 | 3106 |

- [ ] Edge and labels look right. Notes:

## 17. `sibling-606335777556` (train)

- Kind: **sibling**. Edge: **SIBLING**. Labels: **-**
- A: space_ga (`openml:507`), 1834 rows x 7 cols. Recipe: filter_rows({'column': 'XCOORD', 'keep_frac': 0.5902})
- B: space_ga (`openml:507`), 3107 rows x 7 cols. Recipe: scale_numeric({'column': 'EDUCATION', 'factor': 1000.0}) -> scale_numeric({'column': 'INCOME', 'factor': 0.1})

| A column | dtype | missing | distinct |
|---|---|---|---|
| `ln(VOTES/POP)` | float64 | 0 | 1832 |
| `POP` | float64 | 0 | 1783 |
| `EDUCATION` | float64 | 0 | 1750 |
| `HOUSES` | float64 | 0 | 1710 |
| `INCOME` | float64 | 0 | 1833 |
| `XCOORD` | float64 | 0 | 1834 |
| `YCOORD` | float64 | 0 | 1834 |

| B column | dtype | missing | distinct |
|---|---|---|---|
| `ln(VOTES/POP)` | float64 | 0 | 3105 |
| `POP` | float64 | 0 | 3001 |
| `EDUCATION` | float64 | 0 | 2914 |
| `HOUSES` | float64 | 0 | 2832 |
| `INCOME` | float64 | 0 | 3097 |
| `XCOORD` | float64 | 0 | 3107 |
| `YCOORD` | float64 | 0 | 3106 |

- [ ] Edge and labels look right. Notes:

## 18. `unrelated-701608315014` (train)

- Kind: **unrelated**. Edge: **UNRELATED**. Labels: **-**
- A: texture (`openml:40499`), 1712 rows x 41 cols. Recipe: split_rows(test_frac=0.3113) -> test
- B: balance-scale (`openml:11`), 625 rows x 5 cols. Recipe: bin_numeric({'column': 'right-distance', 'n_bins': 4, 'strategy': 'quantile'})

| A column | dtype | missing | distinct |
|---|---|---|---|
| `V1` | float64 | 0 | 589 |
| `V2` | float64 | 0 | 716 |
| `V3` | float64 | 0 | 866 |
| `V4` | float64 | 0 | 752 |
| `V5` | float64 | 0 | 734 |
| `V6` | float64 | 0 | 671 |
| `V7` | float64 | 0 | 690 |
| `V8` | float64 | 0 | 726 |
| `V9` | float64 | 0 | 749 |
| `V10` | float64 | 0 | 907 |
| `V11` | float64 | 0 | 589 |
| `V12` | float64 | 0 | 702 |
| `V13` | float64 | 0 | 919 |
| `V14` | float64 | 0 | 530 |
| `V15` | float64 | 0 | 644 |
| ... 26 more columns | | | |

| B column | dtype | missing | distinct |
|---|---|---|---|
| `left-weight` | float64 | 0 | 5 |
| `left-distance` | float64 | 0 | 5 |
| `right-weight` | float64 | 0 | 5 |
| `right-distance` | Int64 | 0 | 4 |
| `class` | string | 0 | 3 |

- [ ] Edge and labels look right. Notes:

## 19. `false_friend-402991436652` (train)

- Kind: **false_friend**. Edge: **UNRELATED**. Labels: **-**
- A: jm1 (`openml:1053`), 10885 rows x 22 cols. Recipe: (root, unchanged)
- B: jm1 (`openml:1053`), 10885 rows x 22 cols. Recipe: synthesize_like (independent values, same schema)

| A column | dtype | missing | distinct |
|---|---|---|---|
| `loc` | float64 | 0 | 365 |
| `v(g)` | float64 | 0 | 108 |
| `ev(g)` | float64 | 0 | 74 |
| `iv(g)` | float64 | 0 | 82 |
| `n` | float64 | 0 | 806 |
| `v` | float64 | 0 | 3991 |
| `l` | float64 | 0 | 55 |
| `d` | float64 | 0 | 2695 |
| `i` | float64 | 0 | 4268 |
| `e` | float64 | 0 | 6978 |
| `b` | float64 | 0 | 310 |
| `t` | float64 | 0 | 6761 |
| `lOCode` | float64 | 0 | 291 |
| `lOComment` | float64 | 0 | 88 |
| `lOBlank` | float64 | 0 | 95 |
| ... 7 more columns | | | |

| B column | dtype | missing | distinct |
|---|---|---|---|
| `loc` | float64 | 0 | 461 |
| `v(g)` | float64 | 0 | 94 |
| `ev(g)` | float64 | 0 | 52 |
| `iv(g)` | float64 | 0 | 66 |
| `n` | float64 | 0 | 1288 |
| `v` | float64 | 0 | 10794 |
| `l` | float64 | 0 | 115 |
| `d` | float64 | 0 | 5615 |
| `i` | float64 | 0 | 7324 |
| `e` | float64 | 0 | 10885 |
| `b` | float64 | 0 | 404 |
| `t` | float64 | 0 | 10879 |
| `lOCode` | float64 | 0 | 363 |
| `lOComment` | float64 | 0 | 70 |
| `lOBlank` | float64 | 0 | 71 |
| ... 7 more columns | | | |

- [ ] Edge and labels look right. Notes:

## 20. `grandparent-261162083476` (val)

- Kind: **grandparent**. Edge: **PARENT_OF**. Labels: **COLUMN_SUBSET, NUMERIC_TRANSFORM, ROW_SUBSET**
- A: MiniBooNE (`openml:41150`), 19999 rows x 51 cols. Recipe: sample_rows({'frac': 0.15377})
- B: MiniBooNE (`openml:41150`), 15037 rows x 39 cols. Recipe: sample_rows({'frac': 0.15377}) -> filter_rows({'column': 'ParticleID_31', 'keep_frac': 0.7519}) -> scale_numeric({'column': 'ParticleID_37', 'factor': 10.0}) -> drop_columns({'columns': ['ParticleID_1', 'ParticleID_10', 'ParticleID_16', 'ParticleID_20', 'ParticleID_22', 'ParticleID_24', 'ParticleID_25', 'ParticleID_34', 'ParticleID_37', 'ParticleID_39', 'ParticleID_43', 'ParticleID_7']})

| A column | dtype | missing | distinct |
|---|---|---|---|
| `signal` | bool | 0 | 2 |
| `ParticleID_0` | float64 | 0 | 19429 |
| `ParticleID_1` | float64 | 0 | 19440 |
| `ParticleID_2` | float64 | 0 | 19391 |
| `ParticleID_3` | float64 | 0 | 18843 |
| `ParticleID_4` | float64 | 0 | 6338 |
| `ParticleID_5` | float64 | 0 | 16547 |
| `ParticleID_6` | float64 | 0 | 19294 |
| `ParticleID_7` | float64 | 0 | 19059 |
| `ParticleID_8` | float64 | 0 | 17626 |
| `ParticleID_9` | float64 | 0 | 18659 |
| `ParticleID_10` | float64 | 0 | 17605 |
| `ParticleID_11` | float64 | 0 | 19523 |
| `ParticleID_12` | float64 | 0 | 19736 |
| `ParticleID_13` | float64 | 0 | 19308 |
| ... 36 more columns | | | |

| B column | dtype | missing | distinct |
|---|---|---|---|
| `signal` | bool | 0 | 2 |
| `ParticleID_0` | float64 | 0 | 14669 |
| `ParticleID_2` | float64 | 0 | 14553 |
| `ParticleID_3` | float64 | 0 | 14397 |
| `ParticleID_4` | float64 | 0 | 4809 |
| `ParticleID_5` | float64 | 0 | 12659 |
| `ParticleID_6` | float64 | 0 | 14647 |
| `ParticleID_8` | float64 | 0 | 13533 |
| `ParticleID_9` | float64 | 0 | 14226 |
| `ParticleID_11` | float64 | 0 | 14723 |
| `ParticleID_12` | float64 | 0 | 14876 |
| `ParticleID_13` | float64 | 0 | 14485 |
| `ParticleID_14` | float64 | 0 | 14336 |
| `ParticleID_15` | float64 | 0 | 14784 |
| `ParticleID_17` | float64 | 0 | 14785 |
| ... 24 more columns | | | |

- [ ] Edge and labels look right. Notes:

## 21. `merge-963999321555` (train)

- Kind: **merge**. Edge: **PARENT_OF**. Labels: **MERGE**
- A: dionis (`openml:41167`), 10814 rows x 61 cols. Recipe: sample_rows({'frac': 0.048055}) -> split_rows(test_frac=0.4593) -> train
- B: dionis (`openml:41167`), 19999 rows x 61 cols. Recipe: concat_rows of sample_rows({'frac': 0.048055}) -> split_rows(test_frac=0.4593) -> train + sample_rows({'frac': 0.048055}) -> split_rows(test_frac=0.4593) -> test

| A column | dtype | missing | distinct |
|---|---|---|---|
| `class` | string | 0 | 355 |
| `V1` | float64 | 0 | 3697 |
| `V2` | float64 | 0 | 4614 |
| `V3` | float64 | 0 | 67 |
| `V4` | float64 | 0 | 7638 |
| `V5` | float64 | 0 | 2170 |
| `V6` | float64 | 0 | 66 |
| `V7` | float64 | 0 | 3531 |
| `V8` | float64 | 0 | 7952 |
| `V9` | float64 | 0 | 2541 |
| `V10` | float64 | 0 | 1134 |
| `V11` | float64 | 0 | 4895 |
| `V12` | float64 | 0 | 4884 |
| `V13` | float64 | 0 | 6521 |
| `V14` | uint8 | 0 | 1 |
| ... 46 more columns | | | |

| B column | dtype | missing | distinct |
|---|---|---|---|
| `class` | string | 0 | 355 |
| `V1` | float64 | 0 | 4232 |
| `V2` | float64 | 0 | 5514 |
| `V3` | float64 | 0 | 117 |
| `V4` | float64 | 0 | 11666 |
| `V5` | float64 | 0 | 2508 |
| `V6` | float64 | 0 | 114 |
| `V7` | float64 | 0 | 4771 |
| `V8` | float64 | 0 | 12334 |
| `V9` | float64 | 0 | 2969 |
| `V10` | float64 | 0 | 1272 |
| `V11` | float64 | 0 | 6078 |
| `V12` | float64 | 0 | 7000 |
| `V13` | float64 | 0 | 8844 |
| `V14` | uint8 | 0 | 1 |
| ... 46 more columns | | | |

- [ ] Edge and labels look right. Notes:

## 22. `parent_child-993215940743` (train)

- Kind: **parent_child**. Edge: **PARENT_OF**. Labels: **RECODE**
- A: electricity (`openml:151`), 19999 rows x 9 cols. Recipe: sample_rows({'frac': 0.441384})
- B: electricity (`openml:151`), 19999 rows x 9 cols. Recipe: sample_rows({'frac': 0.441384}) -> recode_categories({'column': 'day'})

| A column | dtype | missing | distinct |
|---|---|---|---|
| `date` | float64 | 0 | 933 |
| `day` | string | 0 | 7 |
| `period` | float64 | 0 | 48 |
| `nswprice` | float64 | 0 | 3300 |
| `nswdemand` | float64 | 0 | 4689 |
| `vicprice` | float64 | 0 | 2986 |
| `vicdemand` | float64 | 0 | 2569 |
| `transfer` | float64 | 0 | 1749 |
| `class` | string | 0 | 2 |

| B column | dtype | missing | distinct |
|---|---|---|---|
| `date` | float64 | 0 | 933 |
| `day` | string | 0 | 7 |
| `period` | float64 | 0 | 48 |
| `nswprice` | float64 | 0 | 3300 |
| `nswdemand` | float64 | 0 | 4689 |
| `vicprice` | float64 | 0 | 2986 |
| `vicdemand` | float64 | 0 | 2569 |
| `transfer` | float64 | 0 | 1749 |
| `class` | string | 0 | 2 |

- [ ] Edge and labels look right. Notes:

## 23. `sibling-381701773146` (val)

- Kind: **sibling**. Edge: **SIBLING**. Labels: **-**
- A: christine (`openml:41142`), 5418 rows x 1637 cols. Recipe: integer_encode({'column': 'V1301', 'order': 'sorted'})
- B: christine (`openml:41142`), 5418 rows x 1637 cols. Recipe: change_target({'target': 'class', 'mode': 'relabel'}) -> scale_numeric({'column': 'V1215', 'factor': 10.0})

| A column | dtype | missing | distinct |
|---|---|---|---|
| `class` | string | 0 | 2 |
| `V1` | float64 | 0 | 227 |
| `V2` | float64 | 0 | 562 |
| `V3` | float64 | 0 | 272 |
| `V4` | float64 | 0 | 531 |
| `V5` | float64 | 0 | 561 |
| `V6` | float64 | 0 | 427 |
| `V7` | float64 | 0 | 424 |
| `V8` | float64 | 0 | 488 |
| `V9` | float64 | 0 | 332 |
| `V10` | float64 | 0 | 476 |
| `V11` | float64 | 0 | 632 |
| `V12` | float64 | 0 | 622 |
| `V13` | float64 | 0 | 15 |
| `V14` | float64 | 0 | 470 |
| ... 1622 more columns | | | |

| B column | dtype | missing | distinct |
|---|---|---|---|
| `class` | string | 0 | 2 |
| `V1` | float64 | 0 | 227 |
| `V2` | float64 | 0 | 562 |
| `V3` | float64 | 0 | 272 |
| `V4` | float64 | 0 | 531 |
| `V5` | float64 | 0 | 561 |
| `V6` | float64 | 0 | 427 |
| `V7` | float64 | 0 | 424 |
| `V8` | float64 | 0 | 488 |
| `V9` | float64 | 0 | 332 |
| `V10` | float64 | 0 | 476 |
| `V11` | float64 | 0 | 632 |
| `V12` | float64 | 0 | 622 |
| `V13` | float64 | 0 | 15 |
| `V14` | float64 | 0 | 470 |
| ... 1622 more columns | | | |

- [ ] Edge and labels look right. Notes:

## 24. `unrelated-208061138765` (val)

- Kind: **unrelated**. Edge: **UNRELATED**. Labels: **-**
- A: mfeat-factors (`openml:12`), 2000 rows x 217 cols. Recipe: round_numeric({'column': 'att101', 'step': 10.0})
- B: dna (`openml:40670`), 3186 rows x 172 cols. Recipe: drop_columns({'columns': ['A105', 'A130', 'A175', 'A178', 'A19', 'A87', 'A93', 'A98', 'A99']})

| A column | dtype | missing | distinct |
|---|---|---|---|
| `att1` | int64 | 0 | 390 |
| `att2` | int64 | 0 | 446 |
| `att3` | int64 | 0 | 541 |
| `att4` | int64 | 0 | 440 |
| `att5` | int64 | 0 | 252 |
| `att6` | int64 | 0 | 419 |
| `att7` | uint8 | 0 | 43 |
| `att8` | uint8 | 0 | 39 |
| `att9` | uint8 | 0 | 40 |
| `att10` | uint8 | 0 | 18 |
| `att11` | uint8 | 0 | 19 |
| `att12` | uint8 | 0 | 18 |
| `att13` | int64 | 0 | 336 |
| `att14` | int64 | 0 | 420 |
| `att15` | int64 | 0 | 421 |
| ... 202 more columns | | | |

| B column | dtype | missing | distinct |
|---|---|---|---|
| `A0` | string | 0 | 2 |
| `A1` | string | 0 | 2 |
| `A2` | string | 0 | 2 |
| `A3` | string | 0 | 2 |
| `A4` | string | 0 | 2 |
| `A5` | string | 0 | 2 |
| `A6` | string | 0 | 2 |
| `A7` | string | 0 | 2 |
| `A8` | string | 0 | 2 |
| `A9` | string | 0 | 2 |
| `A10` | string | 0 | 2 |
| `A11` | string | 0 | 2 |
| `A12` | string | 0 | 2 |
| `A13` | string | 0 | 2 |
| `A14` | string | 0 | 2 |
| ... 157 more columns | | | |

- [ ] Edge and labels look right. Notes:

## 25. `false_friend-677937144385` (train)

- Kind: **false_friend**. Edge: **UNRELATED**. Labels: **-**
- A: tic-tac-toe (`openml:50`), 958 rows x 10 cols. Recipe: (root, unchanged)
- B: tic-tac-toe (`openml:50`), 958 rows x 10 cols. Recipe: synthesize_like (independent values, same schema)

| A column | dtype | missing | distinct |
|---|---|---|---|
| `top-left-square` | string | 0 | 3 |
| `top-middle-square` | string | 0 | 3 |
| `top-right-square` | string | 0 | 3 |
| `middle-left-square` | string | 0 | 3 |
| `middle-middle-square` | string | 0 | 3 |
| `middle-right-square` | string | 0 | 3 |
| `bottom-left-square` | string | 0 | 3 |
| `bottom-middle-square` | string | 0 | 3 |
| `bottom-right-square` | string | 0 | 3 |
| `Class` | string | 0 | 2 |

| B column | dtype | missing | distinct |
|---|---|---|---|
| `top-left-square` | string | 0 | 3 |
| `top-middle-square` | string | 0 | 3 |
| `top-right-square` | string | 0 | 3 |
| `middle-left-square` | string | 0 | 3 |
| `middle-middle-square` | string | 0 | 3 |
| `middle-right-square` | string | 0 | 3 |
| `bottom-left-square` | string | 0 | 3 |
| `bottom-middle-square` | string | 0 | 3 |
| `bottom-right-square` | string | 0 | 3 |
| `Class` | string | 0 | 2 |

- [ ] Edge and labels look right. Notes:

## 26. `grandparent-077250796947` (val)

- Kind: **grandparent**. Edge: **PARENT_OF**. Labels: **COLUMN_SUBSET, NUMERIC_TRANSFORM**
- A: churn (`openml:40701`), 5000 rows x 21 cols. Recipe: (root, unchanged)
- B: churn (`openml:40701`), 5000 rows x 15 cols. Recipe: drop_columns({'columns': ['area_code', 'number_vmail_messages', 'state', 'total_intl_calls', 'total_intl_charge', 'total_night_minutes']}) -> scale_numeric({'column': 'total_night_calls', 'factor': 2.54}) -> scale_numeric({'column': 'total_eve_calls', 'factor': 0.001}) -> scale_numeric({'column': 'total_intl_minutes', 'factor': 0.1})

| A column | dtype | missing | distinct |
|---|---|---|---|
| `state` | uint8 | 0 | 51 |
| `account_length` | uint8 | 0 | 218 |
| `area_code` | string | 0 | 3 |
| `phone_number` | float64 | 0 | 5000 |
| `international_plan` | string | 0 | 2 |
| `voice_mail_plan` | string | 0 | 2 |
| `number_vmail_messages` | uint8 | 0 | 48 |
| `total_day_minutes` | float64 | 0 | 1961 |
| `total_day_calls` | uint8 | 0 | 123 |
| `total_day_charge` | float64 | 0 | 1961 |
| `total_eve_minutes` | float64 | 0 | 1879 |
| `total_eve_calls` | uint8 | 0 | 126 |
| `total_eve_charge` | float64 | 0 | 1659 |
| `total_night_minutes` | float64 | 0 | 1853 |
| `total_night_calls` | uint8 | 0 | 131 |
| ... 6 more columns | | | |

| B column | dtype | missing | distinct |
|---|---|---|---|
| `account_length` | uint8 | 0 | 218 |
| `phone_number` | float64 | 0 | 5000 |
| `international_plan` | string | 0 | 2 |
| `voice_mail_plan` | string | 0 | 2 |
| `total_day_minutes` | float64 | 0 | 1961 |
| `total_day_calls` | uint8 | 0 | 123 |
| `total_day_charge` | float64 | 0 | 1961 |
| `total_eve_minutes` | float64 | 0 | 1879 |
| `total_eve_calls` | float64 | 0 | 126 |
| `total_eve_charge` | float64 | 0 | 1659 |
| `total_night_calls` | float64 | 0 | 131 |
| `total_night_charge` | float64 | 0 | 1028 |
| `total_intl_minutes` | float64 | 0 | 170 |
| `number_customer_service_calls` | string | 0 | 10 |
| `class` | string | 0 | 2 |

- [ ] Edge and labels look right. Notes:

## 27. `merge-498281880142` (train)

- Kind: **merge**. Edge: **PARENT_OF**. Labels: **MERGE**
- A: Australian (`openml:40981`), 386 rows x 15 cols. Recipe: split_rows(test_frac=0.4412) -> train
- B: Australian (`openml:40981`), 690 rows x 15 cols. Recipe: concat_rows of split_rows(test_frac=0.4412) -> train + split_rows(test_frac=0.4412) -> test

| A column | dtype | missing | distinct |
|---|---|---|---|
| `A1` | string | 0 | 2 |
| `A2` | float64 | 0 | 251 |
| `A3` | uint8 | 0 | 164 |
| `A4` | string | 0 | 3 |
| `A5` | string | 0 | 13 |
| `A6` | string | 0 | 8 |
| `A7` | uint8 | 0 | 102 |
| `A8` | string | 0 | 2 |
| `A9` | string | 0 | 2 |
| `A10` | uint8 | 0 | 21 |
| `A11` | string | 0 | 2 |
| `A12` | string | 0 | 3 |
| `A13` | uint8 | 0 | 123 |
| `A14` | uint8 | 0 | 145 |
| `A15` | string | 0 | 2 |

| B column | dtype | missing | distinct |
|---|---|---|---|
| `A1` | string | 0 | 2 |
| `A2` | float64 | 0 | 350 |
| `A3` | uint8 | 0 | 215 |
| `A4` | string | 0 | 3 |
| `A5` | string | 0 | 14 |
| `A6` | string | 0 | 8 |
| `A7` | uint8 | 0 | 132 |
| `A8` | string | 0 | 2 |
| `A9` | string | 0 | 2 |
| `A10` | uint8 | 0 | 23 |
| `A11` | string | 0 | 2 |
| `A12` | string | 0 | 3 |
| `A13` | uint8 | 0 | 171 |
| `A14` | uint8 | 0 | 240 |
| `A15` | string | 0 | 2 |

- [ ] Edge and labels look right. Notes:

## 28. `parent_child-253320531119` (train)

- Kind: **parent_child**. Edge: **PARENT_OF**. Labels: **NUMERIC_TRANSFORM**
- A: segment (`openml:40984`), 2310 rows x 17 cols. Recipe: drop_columns({'columns': ['exred.mean', 'region.centroid.col', 'region.centroid.row']})
- B: segment (`openml:40984`), 2310 rows x 17 cols. Recipe: drop_columns({'columns': ['exred.mean', 'region.centroid.col', 'region.centroid.row']}) -> scale_numeric({'column': 'exgreen.mean', 'factor': 0.453592})

| A column | dtype | missing | distinct |
|---|---|---|---|
| `region.pixel.count` | uint8 | 0 | 1 |
| `short.line.density.5` | float64 | 0 | 4 |
| `short.line.density.2` | float64 | 0 | 3 |
| `vedge.mean` | float64 | 0 | 234 |
| `vegde.sd` | float64 | 0 | 1082 |
| `hedge.mean` | float64 | 0 | 262 |
| `hedge.sd` | float64 | 0 | 1180 |
| `intensity.mean` | float64 | 0 | 1271 |
| `rawred.mean` | float64 | 0 | 681 |
| `rawblue.mean` | float64 | 0 | 781 |
| `rawgreen.mean` | float64 | 0 | 691 |
| `exblue.mean` | float64 | 0 | 636 |
| `exgreen.mean` | float64 | 0 | 377 |
| `value.mean` | float64 | 0 | 785 |
| `saturation.mean` | float64 | 0 | 1899 |
| ... 2 more columns | | | |

| B column | dtype | missing | distinct |
|---|---|---|---|
| `region.pixel.count` | uint8 | 0 | 1 |
| `short.line.density.5` | float64 | 0 | 4 |
| `short.line.density.2` | float64 | 0 | 3 |
| `vedge.mean` | float64 | 0 | 234 |
| `vegde.sd` | float64 | 0 | 1082 |
| `hedge.mean` | float64 | 0 | 262 |
| `hedge.sd` | float64 | 0 | 1180 |
| `intensity.mean` | float64 | 0 | 1271 |
| `rawred.mean` | float64 | 0 | 681 |
| `rawblue.mean` | float64 | 0 | 781 |
| `rawgreen.mean` | float64 | 0 | 691 |
| `exblue.mean` | float64 | 0 | 636 |
| `exgreen.mean` | float64 | 0 | 377 |
| `value.mean` | float64 | 0 | 785 |
| `saturation.mean` | float64 | 0 | 1899 |
| ... 2 more columns | | | |

- [ ] Edge and labels look right. Notes:

## 29. `sibling-100810946105` (train)

- Kind: **sibling**. Edge: **SIBLING**. Labels: **-**
- A: sarcos (`openml:44976`), 19999 rows x 28 cols. Recipe: sample_rows({'frac': 0.408722}) -> standardize({'column': 'V4'})
- B: sarcos (`openml:44976`), 19999 rows x 28 cols. Recipe: sample_rows({'frac': 0.408722}) -> scale_numeric({'column': 'V13', 'factor': 0.01})

| A column | dtype | missing | distinct |
|---|---|---|---|
| `V1` | float64 | 0 | 17080 |
| `V2` | float64 | 0 | 14202 |
| `V3` | float64 | 0 | 14649 |
| `V4` | float64 | 0 | 16676 |
| `V5` | float64 | 0 | 13864 |
| `V6` | float64 | 0 | 2604 |
| `V7` | float64 | 0 | 2641 |
| `V8` | float64 | 0 | 19164 |
| `V9` | float64 | 0 | 18771 |
| `V10` | float64 | 0 | 19145 |
| `V11` | float64 | 0 | 19229 |
| `V12` | float64 | 0 | 19011 |
| `V13` | float64 | 0 | 18847 |
| `V14` | float64 | 0 | 19200 |
| `V15` | float64 | 0 | 19271 |
| ... 13 more columns | | | |

| B column | dtype | missing | distinct |
|---|---|---|---|
| `V1` | float64 | 0 | 17080 |
| `V2` | float64 | 0 | 14202 |
| `V3` | float64 | 0 | 14649 |
| `V4` | float64 | 0 | 16676 |
| `V5` | float64 | 0 | 13864 |
| `V6` | float64 | 0 | 2604 |
| `V7` | float64 | 0 | 2641 |
| `V8` | float64 | 0 | 19164 |
| `V9` | float64 | 0 | 18771 |
| `V10` | float64 | 0 | 19145 |
| `V11` | float64 | 0 | 19229 |
| `V12` | float64 | 0 | 19011 |
| `V13` | float64 | 0 | 18847 |
| `V14` | float64 | 0 | 19200 |
| `V15` | float64 | 0 | 19271 |
| ... 13 more columns | | | |

- [ ] Edge and labels look right. Notes:

## 30. `unrelated-510782388174` (train)

- Kind: **unrelated**. Edge: **UNRELATED**. Labels: **-**
- A: diabetes (`openml:37`), 768 rows x 7 cols. Recipe: drop_columns({'columns': ['plas', 'preg']})
- B: wilt (`openml:40983`), 4839 rows x 6 cols. Recipe: add_gaussian_noise({'column': 'Mean_G', 'rel_scale': 0.1667})

| A column | dtype | missing | distinct |
|---|---|---|---|
| `pres` | float64 | 0 | 47 |
| `skin` | float64 | 0 | 51 |
| `insu` | float64 | 0 | 186 |
| `mass` | float64 | 0 | 248 |
| `pedi` | float64 | 0 | 517 |
| `age` | float64 | 0 | 52 |
| `class` | string | 0 | 2 |

| B column | dtype | missing | distinct |
|---|---|---|---|
| `GLCM_Pan` | float64 | 0 | 4777 |
| `Mean_G` | float64 | 0 | 4839 |
| `Mean_R` | float64 | 0 | 4145 |
| `Mean_NIR` | float64 | 0 | 4646 |
| `SD_Plan` | float64 | 0 | 4802 |
| `class` | string | 0 | 2 |

- [ ] Edge and labels look right. Notes:

