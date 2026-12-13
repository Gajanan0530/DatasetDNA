<!-- provenance: git_sha=75652ed4632e7813d335f5e4200fbcccd8a70309 git_dirty=False seed=20260101 created_utc=2026-12-13T15:14:02+00:00 -->
# Phase 1 spot check: 30 benchmark pairs (v2)

For each pair, check that the **edge** and **labels** fit the steps and the two
column summaries. Tick the box if it fits, or write what is wrong. Column summaries
show names, dtypes, missing counts and distinct counts only, never cell values.

## 1. `false_friend-532280236261` (train)

- Kind: **false_friend**. Edge: **UNRELATED**. Labels: **-**
- A: climate-model-simulation-crashes (`openml:40994`), 540 rows x 21 cols. Recipe: (root, unchanged)
- B: climate-model-simulation-crashes (`openml:40994`), 540 rows x 21 cols. Recipe: synthesize_like (independent values, same schema)

| A column | dtype | missing | distinct |
|---|---|---|---|
| `Study` | uint8 | 0 | 3 |
| `Run` | uint8 | 0 | 180 |
| `vconst_corr` | float64 | 0 | 540 |
| `vconst_2` | float64 | 0 | 540 |
| `vconst_3` | float64 | 0 | 540 |
| `vconst_4` | float64 | 0 | 540 |
| `vconst_5` | float64 | 0 | 540 |
| `vconst_7` | float64 | 0 | 540 |
| `ah_corr` | float64 | 0 | 540 |
| `ah_bolus` | float64 | 0 | 540 |
| `slm_corr` | float64 | 0 | 540 |
| `efficiency_factor` | float64 | 0 | 540 |
| `tidal_mix_max` | float64 | 0 | 540 |
| `vertical_decay_scale` | float64 | 0 | 540 |
| `convect_corr` | float64 | 0 | 540 |
| ... 6 more columns | | | |

| B column | dtype | missing | distinct |
|---|---|---|---|
| `Study` | uint8 | 0 | 3 |
| `Run` | uint8 | 0 | 171 |
| `vconst_corr` | float64 | 0 | 540 |
| `vconst_2` | float64 | 0 | 540 |
| `vconst_3` | float64 | 0 | 540 |
| `vconst_4` | float64 | 0 | 540 |
| `vconst_5` | float64 | 0 | 539 |
| `vconst_7` | float64 | 0 | 540 |
| `ah_corr` | float64 | 0 | 540 |
| `ah_bolus` | float64 | 0 | 540 |
| `slm_corr` | float64 | 0 | 538 |
| `efficiency_factor` | float64 | 0 | 539 |
| `tidal_mix_max` | float64 | 0 | 540 |
| `vertical_decay_scale` | float64 | 0 | 540 |
| `convect_corr` | float64 | 0 | 540 |
| ... 6 more columns | | | |

- [ ] Edge and labels look right. Notes:

## 2. `grandparent-492296057839` (train)

- Kind: **grandparent**. Edge: **PARENT_OF**. Labels: **NOISE, ROW_SUBSET**
- A: wave_energy (`openml:44975`), 20000 rows x 49 cols. Recipe: sample_rows({'frac': 0.277778})
- B: wave_energy (`openml:44975`), 11974 rows x 50 cols. Recipe: sample_rows({'frac': 0.277778}) -> add_gaussian_noise({'column': 'y5', 'rel_scale': 0.1475}) -> filter_rows({'column': 'energy8', 'keep_frac': 0.7855}) -> add_id_column({'name': 'row_id'}) -> filter_rows({'column': 'y2', 'keep_frac': 0.7622})

| A column | dtype | missing | distinct |
|---|---|---|---|
| `x1` | float64 | 0 | 16592 |
| `x2` | float64 | 0 | 17079 |
| `x3` | float64 | 0 | 17069 |
| `x4` | float64 | 0 | 17065 |
| `x5` | float64 | 0 | 16518 |
| `x6` | float64 | 0 | 16823 |
| `x7` | float64 | 0 | 17179 |
| `x8` | float64 | 0 | 17273 |
| `x9` | float64 | 0 | 17072 |
| `x10` | float64 | 0 | 16966 |
| `x11` | float64 | 0 | 16739 |
| `x12` | float64 | 0 | 16392 |
| `x13` | float64 | 0 | 16682 |
| `x14` | float64 | 0 | 16880 |
| `x15` | float64 | 0 | 16986 |
| ... 34 more columns | | | |

| B column | dtype | missing | distinct |
|---|---|---|---|
| `x1` | float64 | 0 | 9811 |
| `x2` | float64 | 0 | 10436 |
| `x3` | float64 | 0 | 10373 |
| `x4` | float64 | 0 | 10237 |
| `x5` | float64 | 0 | 9851 |
| `x6` | float64 | 0 | 10083 |
| `x7` | float64 | 0 | 10308 |
| `x8` | float64 | 0 | 10551 |
| `x9` | float64 | 0 | 10372 |
| `x10` | float64 | 0 | 10181 |
| `x11` | float64 | 0 | 10019 |
| `x12` | float64 | 0 | 9721 |
| `x13` | float64 | 0 | 10064 |
| `x14` | float64 | 0 | 10188 |
| `x15` | float64 | 0 | 10156 |
| ... 35 more columns | | | |

- [ ] Edge and labels look right. Notes:

## 3. `merge-867040475199` (val)

- Kind: **merge**. Edge: **PARENT_OF**. Labels: **MERGE**
- A: kc2 (`openml:1063`), 281 rows x 22 cols. Recipe: split_rows(test_frac=0.4636) -> train
- B: kc2 (`openml:1063`), 522 rows x 22 cols. Recipe: concat_rows of split_rows(test_frac=0.4636) -> train + split_rows(test_frac=0.4636) -> test

| A column | dtype | missing | distinct |
|---|---|---|---|
| `loc` | float64 | 0 | 94 |
| `v(g)` | float64 | 0 | 35 |
| `ev(g)` | float64 | 0 | 16 |
| `iv(g)` | float64 | 0 | 25 |
| `n` | float64 | 0 | 134 |
| `v` | float64 | 0 | 176 |
| `l` | float64 | 0 | 41 |
| `d` | float64 | 0 | 156 |
| `i` | float64 | 0 | 184 |
| `e` | float64 | 0 | 189 |
| `b` | float64 | 0 | 65 |
| `t` | float64 | 0 | 190 |
| `lOCode` | float64 | 0 | 85 |
| `lOComment` | uint8 | 0 | 24 |
| `lOBlank` | uint8 | 0 | 31 |
| ... 7 more columns | | | |

| B column | dtype | missing | distinct |
|---|---|---|---|
| `loc` | float64 | 0 | 123 |
| `v(g)` | float64 | 0 | 37 |
| `ev(g)` | float64 | 0 | 21 |
| `iv(g)` | float64 | 0 | 26 |
| `n` | float64 | 0 | 196 |
| `v` | float64 | 0 | 297 |
| `l` | float64 | 0 | 44 |
| `d` | float64 | 0 | 254 |
| `i` | float64 | 0 | 319 |
| `e` | float64 | 0 | 329 |
| `b` | float64 | 0 | 86 |
| `t` | float64 | 0 | 330 |
| `lOCode` | float64 | 0 | 112 |
| `lOComment` | uint8 | 0 | 28 |
| `lOBlank` | uint8 | 0 | 35 |
| ... 7 more columns | | | |

- [ ] Edge and labels look right. Notes:

## 4. `parent_child-408262385733` (train)

- Kind: **parent_child**. Edge: **PARENT_OF**. Labels: **COLUMN_SUBSET, NUMERIC_TRANSFORM**
- A: video_transcoding (`openml:44974`), 19999 rows x 21 cols. Recipe: sample_rows({'frac': 0.290765})
- B: video_transcoding (`openml:44974`), 19999 rows x 15 cols. Recipe: sample_rows({'frac': 0.290765}) -> round_numeric({'column': 'i', 'step': 10.0}) -> drop_columns({'columns': ['b', 'bitrate', 'i_size', 'id', 'o_bitrate', 'p']})

| A column | dtype | missing | distinct |
|---|---|---|---|
| `id` | string | 0 | 386 |
| `duration` | float64 | 0 | 386 |
| `codec` | string | 0 | 4 |
| `width` | float64 | 0 | 6 |
| `height` | float64 | 0 | 6 |
| `bitrate` | float64 | 0 | 386 |
| `framerate` | float64 | 0 | 110 |
| `i` | float64 | 0 | 187 |
| `p` | float64 | 0 | 382 |
| `b` | float64 | 0 | 8 |
| `frames` | float64 | 0 | 383 |
| `i_size` | float64 | 0 | 386 |
| `p_size` | float64 | 0 | 386 |
| `size` | float64 | 0 | 386 |
| `o_codec` | string | 0 | 4 |
| ... 6 more columns | | | |

| B column | dtype | missing | distinct |
|---|---|---|---|
| `duration` | float64 | 0 | 386 |
| `codec` | string | 0 | 4 |
| `width` | float64 | 0 | 6 |
| `height` | float64 | 0 | 6 |
| `framerate` | float64 | 0 | 110 |
| `i` | float64 | 0 | 46 |
| `frames` | float64 | 0 | 383 |
| `p_size` | float64 | 0 | 386 |
| `size` | float64 | 0 | 386 |
| `o_codec` | string | 0 | 4 |
| `o_framerate` | float64 | 0 | 5 |
| `o_width` | float64 | 0 | 6 |
| `o_height` | float64 | 0 | 6 |
| `umem` | float64 | 0 | 3210 |
| `utime` | float64 | 0 | 6202 |

- [ ] Edge and labels look right. Notes:

## 5. `sibling-302845318460` (train)

- Kind: **sibling**. Edge: **SIBLING**. Labels: **-**
- A: brazilian_houses (`openml:44990`), 10692 rows x 12 cols. Recipe: round_numeric({'column': 'area', 'step': 100.0}) -> drop_columns({'columns': ['rooms']})
- B: brazilian_houses (`openml:44990`), 10692 rows x 14 cols. Recipe: one_hot({'column': 'furniture'})

| A column | dtype | missing | distinct |
|---|---|---|---|
| `city` | string | 0 | 5 |
| `area` | float64 | 0 | 17 |
| `bathroom` | uint8 | 0 | 10 |
| `parking_spaces` | uint8 | 0 | 11 |
| `floor` | string | 0 | 35 |
| `animal` | string | 0 | 2 |
| `furniture` | string | 0 | 2 |
| `hoa` | float64 | 0 | 1679 |
| `rent_amount` | float64 | 0 | 1195 |
| `property_tax` | float64 | 0 | 1243 |
| `fire_insurance` | float64 | 0 | 216 |
| `total` | float64 | 0 | 5751 |

| B column | dtype | missing | distinct |
|---|---|---|---|
| `city` | string | 0 | 5 |
| `area` | float64 | 0 | 517 |
| `rooms` | uint8 | 0 | 11 |
| `bathroom` | uint8 | 0 | 10 |
| `parking_spaces` | uint8 | 0 | 11 |
| `floor` | string | 0 | 35 |
| `animal` | string | 0 | 2 |
| `hoa` | float64 | 0 | 1679 |
| `rent_amount` | float64 | 0 | 1195 |
| `property_tax` | float64 | 0 | 1243 |
| `fire_insurance` | float64 | 0 | 216 |
| `total` | float64 | 0 | 5751 |
| `furniture__0` | int64 | 0 | 2 |
| `furniture__1` | int64 | 0 | 2 |

- [ ] Edge and labels look right. Notes:

## 6. `unrelated-617873792190` (train)

- Kind: **unrelated**. Edge: **UNRELATED**. Labels: **-**
- A: wilt (`openml:40983`), 3603 rows x 6 cols. Recipe: round_numeric({'column': 'Mean_G', 'step': 10.0}) -> standardize({'column': 'Mean_R'}) -> filter_rows({'column': 'GLCM_Pan', 'keep_frac': 0.7446})
- B: socmob (`openml:541`), 1156 rows x 6 cols. Recipe: integer_encode({'column': 'family_structure', 'order': 'random'})

| A column | dtype | missing | distinct |
|---|---|---|---|
| `GLCM_Pan` | float64 | 0 | 3556 |
| `Mean_G` | float64 | 0 | 59 |
| `Mean_R` | float64 | 0 | 3236 |
| `Mean_NIR` | float64 | 0 | 3506 |
| `SD_Plan` | float64 | 0 | 3573 |
| `class` | string | 0 | 2 |

| B column | dtype | missing | distinct |
|---|---|---|---|
| `fathers_occupation` | string | 0 | 17 |
| `sons_occupation` | string | 0 | 17 |
| `family_structure` | Int64 | 0 | 2 |
| `race` | string | 0 | 2 |
| `counts_for_sons_first_occupation` | float64 | 0 | 358 |
| `counts_for_sons_current_occupation` | float64 | 0 | 361 |

- [ ] Edge and labels look right. Notes:

## 7. `false_friend-953520809544` (train)

- Kind: **false_friend**. Edge: **UNRELATED**. Labels: **-**
- A: geographical_origin_of_music (`openml:44965`), 1059 rows x 118 cols. Recipe: (root, unchanged)
- B: geographical_origin_of_music (`openml:44965`), 1059 rows x 118 cols. Recipe: synthesize_like (independent values, same schema)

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
| `V1` | float64 | 0 | 1055 |
| `V2` | float64 | 0 | 1049 |
| `V3` | float64 | 0 | 1056 |
| `V4` | float64 | 0 | 1054 |
| `V5` | float64 | 0 | 1059 |
| `V6` | float64 | 0 | 1058 |
| `V7` | float64 | 0 | 1059 |
| `V8` | float64 | 0 | 1058 |
| `V9` | float64 | 0 | 1057 |
| `V10` | float64 | 0 | 1057 |
| `V11` | float64 | 0 | 1059 |
| `V12` | float64 | 0 | 1057 |
| `V13` | float64 | 0 | 1057 |
| `V14` | float64 | 0 | 1057 |
| `V15` | float64 | 0 | 1059 |
| ... 103 more columns | | | |

- [ ] Edge and labels look right. Notes:

## 8. `grandparent-835045397319` (train)

- Kind: **grandparent**. Edge: **PARENT_OF**. Labels: **NUMERIC_TRANSFORM**
- A: Satellite (`openml:40900`), 5100 rows x 37 cols. Recipe: (root, unchanged)
- B: Satellite (`openml:40900`), 5100 rows x 37 cols. Recipe: scale_numeric({'column': 'V28', 'factor': 1000.0}) -> scale_numeric({'column': 'V15', 'factor': 10.0})

| A column | dtype | missing | distinct |
|---|---|---|---|
| `V1` | uint8 | 0 | 49 |
| `V2` | uint8 | 0 | 81 |
| `V3` | uint8 | 0 | 69 |
| `V4` | uint8 | 0 | 78 |
| `V5` | uint8 | 0 | 48 |
| `V6` | uint8 | 0 | 76 |
| `V7` | uint8 | 0 | 68 |
| `V8` | uint8 | 0 | 76 |
| `V9` | uint8 | 0 | 47 |
| `V10` | uint8 | 0 | 77 |
| `V11` | uint8 | 0 | 69 |
| `V12` | uint8 | 0 | 81 |
| `V13` | uint8 | 0 | 49 |
| `V14` | uint8 | 0 | 77 |
| `V15` | uint8 | 0 | 67 |
| ... 22 more columns | | | |

| B column | dtype | missing | distinct |
|---|---|---|---|
| `V1` | uint8 | 0 | 49 |
| `V2` | uint8 | 0 | 81 |
| `V3` | uint8 | 0 | 69 |
| `V4` | uint8 | 0 | 78 |
| `V5` | uint8 | 0 | 48 |
| `V6` | uint8 | 0 | 76 |
| `V7` | uint8 | 0 | 68 |
| `V8` | uint8 | 0 | 76 |
| `V9` | uint8 | 0 | 47 |
| `V10` | uint8 | 0 | 77 |
| `V11` | uint8 | 0 | 69 |
| `V12` | uint8 | 0 | 81 |
| `V13` | uint8 | 0 | 49 |
| `V14` | uint8 | 0 | 77 |
| `V15` | float64 | 0 | 67 |
| ... 22 more columns | | | |

- [ ] Edge and labels look right. Notes:

## 9. `merge-025328315045` (train)

- Kind: **merge**. Edge: **PARENT_OF**. Labels: **MERGE**
- A: bank-marketing (`openml:1461`), 11928 rows x 17 cols. Recipe: sample_rows({'frac': 0.44237}) -> split_rows(test_frac=0.4036) -> train
- B: bank-marketing (`openml:1461`), 19999 rows x 17 cols. Recipe: concat_rows of sample_rows({'frac': 0.44237}) -> split_rows(test_frac=0.4036) -> train + sample_rows({'frac': 0.44237}) -> split_rows(test_frac=0.4036) -> test

| A column | dtype | missing | distinct |
|---|---|---|---|
| `V1` | uint8 | 0 | 76 |
| `V2` | string | 0 | 12 |
| `V3` | string | 0 | 3 |
| `V4` | string | 0 | 4 |
| `V5` | string | 0 | 2 |
| `V6` | float64 | 0 | 4040 |
| `V7` | string | 0 | 2 |
| `V8` | string | 0 | 2 |
| `V9` | string | 0 | 3 |
| `V10` | uint8 | 0 | 31 |
| `V11` | string | 0 | 12 |
| `V12` | float64 | 0 | 1168 |
| `V13` | uint8 | 0 | 39 |
| `V14` | float64 | 0 | 414 |
| `V15` | float64 | 0 | 31 |
| ... 2 more columns | | | |

| B column | dtype | missing | distinct |
|---|---|---|---|
| `V1` | uint8 | 0 | 77 |
| `V2` | string | 0 | 12 |
| `V3` | string | 0 | 3 |
| `V4` | string | 0 | 4 |
| `V5` | string | 0 | 2 |
| `V6` | float64 | 0 | 5173 |
| `V7` | string | 0 | 2 |
| `V8` | string | 0 | 2 |
| `V9` | string | 0 | 3 |
| `V10` | uint8 | 0 | 31 |
| `V11` | string | 0 | 12 |
| `V12` | float64 | 0 | 1337 |
| `V13` | uint8 | 0 | 43 |
| `V14` | float64 | 0 | 471 |
| `V15` | float64 | 0 | 32 |
| ... 2 more columns | | | |

- [ ] Edge and labels look right. Notes:

## 10. `parent_child-939366650642` (train)

- Kind: **parent_child**. Edge: **PARENT_OF**. Labels: **ROW_SUBSET**
- A: sensory (`openml:546`), 576 rows x 12 cols. Recipe: (root, unchanged)
- B: sensory (`openml:546`), 338 rows x 12 cols. Recipe: sample_rows({'frac': 0.6786}) -> sample_rows({'frac': 0.8677})

| A column | dtype | missing | distinct |
|---|---|---|---|
| `Occasion` | string | 0 | 2 |
| `Judges` | string | 0 | 6 |
| `Interval` | string | 0 | 3 |
| `Sittings` | string | 0 | 4 |
| `Position` | string | 0 | 4 |
| `Squares` | string | 0 | 2 |
| `Rows` | string | 0 | 3 |
| `Columns` | string | 0 | 4 |
| `Halfplot` | string | 0 | 2 |
| `Trellis` | string | 0 | 4 |
| `Method` | string | 0 | 2 |
| `Score` | float64 | 0 | 11 |

| B column | dtype | missing | distinct |
|---|---|---|---|
| `Occasion` | string | 0 | 2 |
| `Judges` | string | 0 | 6 |
| `Interval` | string | 0 | 3 |
| `Sittings` | string | 0 | 4 |
| `Position` | string | 0 | 4 |
| `Squares` | string | 0 | 2 |
| `Rows` | string | 0 | 3 |
| `Columns` | string | 0 | 4 |
| `Halfplot` | string | 0 | 2 |
| `Trellis` | string | 0 | 4 |
| `Method` | string | 0 | 2 |
| `Score` | float64 | 0 | 11 |

- [ ] Edge and labels look right. Notes:

## 11. `sibling-578975090635` (train)

- Kind: **sibling**. Edge: **SIBLING**. Labels: **-**
- A: student_performance_por (`openml:44967`), 649 rows x 19 cols. Recipe: drop_columns({'columns': ['G2', 'Pstatus', 'absences', 'age', 'famsup', 'goout', 'higher', 'reason']}) -> drop_columns({'columns': ['Fedu', 'Fjob', 'Walc', 'famrel', 'freetime', 'internet']}) -> change_target({'target': 'G3', 'mode': 'merge'})
- B: student_performance_por (`openml:44967`), 649 rows x 32 cols. Recipe: bin_numeric({'column': 'G2', 'n_bins': 4, 'strategy': 'uniform'}) -> drop_columns({'columns': ['Walc']})

| A column | dtype | missing | distinct |
|---|---|---|---|
| `school` | string | 0 | 2 |
| `sex` | string | 0 | 2 |
| `address` | string | 0 | 2 |
| `famsize` | string | 0 | 2 |
| `Medu` | uint8 | 0 | 5 |
| `Mjob` | string | 0 | 5 |
| `guardian` | string | 0 | 3 |
| `traveltime` | uint8 | 0 | 4 |
| `studytime` | uint8 | 0 | 4 |
| `failures` | uint8 | 0 | 4 |
| `schoolsup` | string | 0 | 2 |
| `paid` | string | 0 | 2 |
| `activities` | string | 0 | 2 |
| `nursery` | string | 0 | 2 |
| `romantic` | string | 0 | 2 |
| ... 4 more columns | | | |

| B column | dtype | missing | distinct |
|---|---|---|---|
| `school` | string | 0 | 2 |
| `sex` | string | 0 | 2 |
| `age` | uint8 | 0 | 8 |
| `address` | string | 0 | 2 |
| `famsize` | string | 0 | 2 |
| `Pstatus` | string | 0 | 2 |
| `Medu` | uint8 | 0 | 5 |
| `Fedu` | uint8 | 0 | 5 |
| `Mjob` | string | 0 | 5 |
| `Fjob` | string | 0 | 5 |
| `reason` | string | 0 | 4 |
| `guardian` | string | 0 | 3 |
| `traveltime` | uint8 | 0 | 4 |
| `studytime` | uint8 | 0 | 4 |
| `failures` | uint8 | 0 | 4 |
| ... 17 more columns | | | |

- [ ] Edge and labels look right. Notes:

## 12. `unrelated-188275378736` (val)

- Kind: **unrelated**. Edge: **UNRELATED**. Labels: **-**
- A: mfeat-morphological (`openml:18`), 2000 rows x 7 cols. Recipe: change_target({'target': 'class', 'mode': 'binarize'}) -> round_numeric({'column': 'att2', 'step': 1.0})
- B: dna (`openml:40670`), 1995 rows x 181 cols. Recipe: split_rows(test_frac=0.374) -> train

| A column | dtype | missing | distinct |
|---|---|---|---|
| `att1` | float64 | 0 | 3 |
| `att2` | float64 | 0 | 7 |
| `att3` | float64 | 0 | 6 |
| `att4` | float64 | 0 | 1717 |
| `att5` | float64 | 0 | 1886 |
| `att6` | float64 | 0 | 1888 |
| `class` | int64 | 0 | 2 |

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
| ... 166 more columns | | | |

- [ ] Edge and labels look right. Notes:

## 13. `false_friend-062559092818` (train)

- Kind: **false_friend**. Edge: **UNRELATED**. Labels: **-**
- A: breast-w (`openml:15`), 699 rows x 10 cols. Recipe: (root, unchanged)
- B: breast-w (`openml:15`), 699 rows x 10 cols. Recipe: synthesize_like (independent values, same schema)

| A column | dtype | missing | distinct |
|---|---|---|---|
| `Clump_Thickness` | float64 | 0 | 10 |
| `Cell_Size_Uniformity` | float64 | 0 | 10 |
| `Cell_Shape_Uniformity` | float64 | 0 | 10 |
| `Marginal_Adhesion` | float64 | 0 | 10 |
| `Single_Epi_Cell_Size` | float64 | 0 | 10 |
| `Bare_Nuclei` | float64 | 16 | 10 |
| `Bland_Chromatin` | float64 | 0 | 10 |
| `Normal_Nucleoli` | float64 | 0 | 10 |
| `Mitoses` | float64 | 0 | 9 |
| `Class` | string | 0 | 2 |

| B column | dtype | missing | distinct |
|---|---|---|---|
| `Clump_Thickness` | float64 | 0 | 10 |
| `Cell_Size_Uniformity` | float64 | 0 | 10 |
| `Cell_Shape_Uniformity` | float64 | 0 | 10 |
| `Marginal_Adhesion` | float64 | 0 | 10 |
| `Single_Epi_Cell_Size` | float64 | 0 | 10 |
| `Bare_Nuclei` | float64 | 15 | 10 |
| `Bland_Chromatin` | float64 | 0 | 10 |
| `Normal_Nucleoli` | float64 | 0 | 10 |
| `Mitoses` | float64 | 0 | 9 |
| `Class` | string | 0 | 2 |

- [ ] Edge and labels look right. Notes:

## 14. `grandparent-307058793933` (val)

- Kind: **grandparent**. Edge: **PARENT_OF**. Labels: **COLUMN_SUBSET, NUMERIC_TRANSFORM, TARGET_CHANGE**
- A: christine (`openml:41142`), 5418 rows x 1637 cols. Recipe: (root, unchanged)
- B: christine (`openml:41142`), 5418 rows x 1637 cols. Recipe: change_target({'target': 'class', 'mode': 'relabel'}) -> scale_numeric({'column': 'V373', 'factor': 0.001}) -> add_id_column({'name': 'row_id'}) -> bin_numeric({'column': 'V515', 'n_bins': 8, 'strategy': 'quantile'}) -> round_numeric({'column': 'V598', 'step': 10.0}) -> drop_columns({'columns': ['V290']})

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

## 15. `merge-813584757651` (val)

- Kind: **merge**. Edge: **PARENT_OF**. Labels: **MERGE**
- A: mfeat-karhunen (`openml:16`), 1302 rows x 65 cols. Recipe: split_rows(test_frac=0.3491) -> train
- B: mfeat-karhunen (`openml:16`), 2000 rows x 65 cols. Recipe: concat_rows of split_rows(test_frac=0.3491) -> train + split_rows(test_frac=0.3491) -> test

| A column | dtype | missing | distinct |
|---|---|---|---|
| `att1` | float64 | 0 | 1300 |
| `att2` | float64 | 0 | 1300 |
| `att3` | float64 | 0 | 1300 |
| `att4` | float64 | 0 | 1300 |
| `att5` | float64 | 0 | 1300 |
| `att6` | float64 | 0 | 1300 |
| `att7` | float64 | 0 | 1300 |
| `att8` | float64 | 0 | 1300 |
| `att9` | float64 | 0 | 1300 |
| `att10` | float64 | 0 | 1300 |
| `att11` | float64 | 0 | 1300 |
| `att12` | float64 | 0 | 1300 |
| `att13` | float64 | 0 | 1300 |
| `att14` | float64 | 0 | 1300 |
| `att15` | float64 | 0 | 1300 |
| ... 50 more columns | | | |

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
| ... 50 more columns | | | |

- [ ] Edge and labels look right. Notes:

## 16. `parent_child-593649506193` (train)

- Kind: **parent_child**. Edge: **PARENT_OF**. Labels: **COLUMN_SUBSET, RECODE**
- A: Click_prediction_small (`openml:42733`), 20000 rows x 12 cols. Recipe: sample_rows({'frac': 0.500651})
- B: Click_prediction_small (`openml:42733`), 20000 rows x 11 cols. Recipe: sample_rows({'frac': 0.500651}) -> recode_categories({'column': 'position'}) -> drop_columns({'columns': ['description_id']})

| A column | dtype | missing | distinct |
|---|---|---|---|
| `click` | string | 0 | 2 |
| `impression` | float64 | 0 | 74 |
| `url_hash` | float64 | 0 | 4698 |
| `ad_id` | string | 0 | 11383 |
| `advertiser_id` | string | 0 | 4250 |
| `depth` | uint8 | 0 | 3 |
| `position` | uint8 | 0 | 3 |
| `query_id` | float64 | 0 | 16126 |
| `keyword_id` | string | 0 | 11636 |
| `title_id` | string | 0 | 13880 |
| `description_id` | string | 0 | 12456 |
| `user_id` | string | 0 | 15177 |

| B column | dtype | missing | distinct |
|---|---|---|---|
| `click` | string | 0 | 2 |
| `impression` | float64 | 0 | 74 |
| `url_hash` | float64 | 0 | 4698 |
| `ad_id` | string | 0 | 11383 |
| `advertiser_id` | string | 0 | 4250 |
| `depth` | uint8 | 0 | 3 |
| `position` | string | 0 | 3 |
| `query_id` | float64 | 0 | 16126 |
| `keyword_id` | string | 0 | 11636 |
| `title_id` | string | 0 | 13880 |
| `user_id` | string | 0 | 15177 |

- [ ] Edge and labels look right. Notes:

## 17. `sibling-609223445447` (train)

- Kind: **sibling**. Edge: **SIBLING**. Labels: **-**
- A: abalone (`openml:42726`), 4177 rows x 9 cols. Recipe: recode_categories({'column': 'Sex'}) -> add_gaussian_noise({'column': 'Shucked_weight', 'rel_scale': 0.0495})
- B: abalone (`openml:42726`), 4177 rows x 7 cols. Recipe: drop_columns({'columns': ['Length', 'Shell_weight']}) -> recode_categories({'column': 'Sex'})

| A column | dtype | missing | distinct |
|---|---|---|---|
| `Sex` | string | 0 | 3 |
| `Length` | float64 | 0 | 134 |
| `Diameter` | float64 | 0 | 111 |
| `Height` | float64 | 0 | 51 |
| `Whole_weight` | float64 | 0 | 2429 |
| `Shucked_weight` | float64 | 0 | 4177 |
| `Viscera_weight` | float64 | 0 | 880 |
| `Shell_weight` | float64 | 0 | 926 |
| `Class_number_of_rings` | uint8 | 0 | 28 |

| B column | dtype | missing | distinct |
|---|---|---|---|
| `Sex` | string | 0 | 3 |
| `Diameter` | float64 | 0 | 111 |
| `Height` | float64 | 0 | 51 |
| `Whole_weight` | float64 | 0 | 2429 |
| `Shucked_weight` | float64 | 0 | 1515 |
| `Viscera_weight` | float64 | 0 | 880 |
| `Class_number_of_rings` | uint8 | 0 | 28 |

- [ ] Edge and labels look right. Notes:

## 18. `unrelated-760623254697` (train)

- Kind: **unrelated**. Edge: **UNRELATED**. Labels: **-**
- A: tic-tac-toe (`openml:50`), 958 rows x 8 cols. Recipe: drop_columns({'columns': ['middle-middle-square', 'middle-right-square']}) -> recode_categories({'column': 'top-right-square'})
- B: Moneyball (`openml:41021`), 867 rows x 15 cols. Recipe: sample_rows({'frac': 0.7041})

| A column | dtype | missing | distinct |
|---|---|---|---|
| `top-left-square` | string | 0 | 3 |
| `top-middle-square` | string | 0 | 3 |
| `top-right-square` | string | 0 | 3 |
| `middle-left-square` | string | 0 | 3 |
| `bottom-left-square` | string | 0 | 3 |
| `bottom-middle-square` | string | 0 | 3 |
| `bottom-right-square` | string | 0 | 3 |
| `Class` | string | 0 | 2 |

| B column | dtype | missing | distinct |
|---|---|---|---|
| `Team` | string | 0 | 39 |
| `League` | string | 0 | 2 |
| `Year` | int64 | 0 | 47 |
| `RS` | int64 | 0 | 343 |
| `RA` | int64 | 0 | 345 |
| `W` | uint8 | 0 | 60 |
| `OBP` | float64 | 0 | 83 |
| `SLG` | float64 | 0 | 154 |
| `BA` | float64 | 0 | 70 |
| `Playoffs` | string | 0 | 2 |
| `RankSeason` | string | 698 | 7 |
| `RankPlayoffs` | string | 698 | 5 |
| `G` | string | 0 | 7 |
| `OOBP` | float64 | 556 | 68 |
| `OSLG` | float64 | 556 | 103 |

- [ ] Edge and labels look right. Notes:

## 19. `false_friend-451122338441` (train)

- Kind: **false_friend**. Edge: **UNRELATED**. Labels: **-**
- A: sarcos (`openml:44976`), 19999 rows x 28 cols. Recipe: sample_rows({'frac': 0.408722})
- B: sarcos (`openml:44976`), 19999 rows x 28 cols. Recipe: sample_rows({'frac': 0.408722}) -> synthesize_like (independent values, same schema)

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
| `V1` | float64 | 0 | 18475 |
| `V2` | float64 | 0 | 16029 |
| `V3` | float64 | 0 | 16911 |
| `V4` | float64 | 0 | 18139 |
| `V5` | float64 | 0 | 16313 |
| `V6` | float64 | 0 | 4630 |
| `V7` | float64 | 0 | 4924 |
| `V8` | float64 | 0 | 19323 |
| `V9` | float64 | 0 | 18876 |
| `V10` | float64 | 0 | 19280 |
| `V11` | float64 | 0 | 19513 |
| `V12` | float64 | 0 | 19031 |
| `V13` | float64 | 0 | 18639 |
| `V14` | float64 | 0 | 19454 |
| `V15` | float64 | 0 | 19359 |
| ... 13 more columns | | | |

- [ ] Edge and labels look right. Notes:

## 20. `grandparent-226655520750` (train)

- Kind: **grandparent**. Edge: **PARENT_OF**. Labels: **COLUMN_SUBSET, ROW_SUBSET**
- A: space_ga (`openml:507`), 3107 rows x 7 cols. Recipe: (root, unchanged)
- B: space_ga (`openml:507`), 1020 rows x 6 cols. Recipe: drop_columns({'columns': ['POP']}) -> sample_rows({'frac': 0.8238}) -> sample_rows({'frac': 0.3988})

| A column | dtype | missing | distinct |
|---|---|---|---|
| `ln(VOTES/POP)` | float64 | 0 | 3105 |
| `POP` | float64 | 0 | 3001 |
| `EDUCATION` | float64 | 0 | 2914 |
| `HOUSES` | float64 | 0 | 2832 |
| `INCOME` | float64 | 0 | 3097 |
| `XCOORD` | float64 | 0 | 3107 |
| `YCOORD` | float64 | 0 | 3106 |

| B column | dtype | missing | distinct |
|---|---|---|---|
| `ln(VOTES/POP)` | float64 | 0 | 1020 |
| `EDUCATION` | float64 | 0 | 996 |
| `HOUSES` | float64 | 0 | 981 |
| `INCOME` | float64 | 0 | 1018 |
| `XCOORD` | float64 | 0 | 1020 |
| `YCOORD` | float64 | 0 | 1020 |

- [ ] Edge and labels look right. Notes:

## 21. `merge-937653039383` (train)

- Kind: **merge**. Edge: **PARENT_OF**. Labels: **MERGE**
- A: black_friday (`openml:41540`), 13330 rows x 10 cols. Recipe: sample_rows({'frac': 0.119889}) -> split_rows(test_frac=0.3335) -> train
- B: black_friday (`openml:41540`), 20000 rows x 10 cols. Recipe: concat_rows of sample_rows({'frac': 0.119889}) -> split_rows(test_frac=0.3335) -> train + sample_rows({'frac': 0.119889}) -> split_rows(test_frac=0.3335) -> test

| A column | dtype | missing | distinct |
|---|---|---|---|
| `Gender` | string | 0 | 2 |
| `Age` | string | 0 | 7 |
| `Occupation` | uint8 | 0 | 21 |
| `City_Category` | string | 0 | 3 |
| `Stay_In_Current_City_Years` | string | 0 | 5 |
| `Marital_Status` | uint8 | 0 | 2 |
| `Product_Category_1` | uint8 | 0 | 12 |
| `Product_Category_2` | uint8 | 0 | 14 |
| `Product_Category_3` | uint8 | 0 | 15 |
| `Purchase` | float64 | 0 | 6822 |

| B column | dtype | missing | distinct |
|---|---|---|---|
| `Gender` | string | 0 | 2 |
| `Age` | string | 0 | 7 |
| `Occupation` | uint8 | 0 | 21 |
| `City_Category` | string | 0 | 3 |
| `Stay_In_Current_City_Years` | string | 0 | 5 |
| `Marital_Status` | uint8 | 0 | 2 |
| `Product_Category_1` | uint8 | 0 | 12 |
| `Product_Category_2` | uint8 | 0 | 14 |
| `Product_Category_3` | uint8 | 0 | 15 |
| `Purchase` | float64 | 0 | 8262 |

- [ ] Edge and labels look right. Notes:

## 22. `parent_child-993446642271` (train)

- Kind: **parent_child**. Edge: **PARENT_OF**. Labels: **RECODE**
- A: cylinder-bands (`openml:6332`), 540 rows x 40 cols. Recipe: (root, unchanged)
- B: cylinder-bands (`openml:6332`), 540 rows x 40 cols. Recipe: recode_categories({'column': 'direct_steam'})

| A column | dtype | missing | distinct |
|---|---|---|---|
| `timestamp` | string | 0 | 296 |
| `cylinder_number` | string | 0 | 429 |
| `customer` | string | 0 | 71 |
| `job_number` | int64 | 0 | 262 |
| `grain_screened` | string | 49 | 2 |
| `ink_color` | string | 0 | 1 |
| `proof_on_ctd_ink` | string | 57 | 2 |
| `blade_mfg` | string | 60 | 2 |
| `cylinder_division` | string | 0 | 1 |
| `paper_type` | string | 0 | 3 |
| `ink_type` | string | 0 | 3 |
| `direct_steam` | string | 25 | 2 |
| `solvent_type` | string | 55 | 3 |
| `type_on_cylinder` | string | 18 | 2 |
| `press_type` | string | 0 | 4 |
| ... 25 more columns | | | |

| B column | dtype | missing | distinct |
|---|---|---|---|
| `timestamp` | string | 0 | 296 |
| `cylinder_number` | string | 0 | 429 |
| `customer` | string | 0 | 71 |
| `job_number` | int64 | 0 | 262 |
| `grain_screened` | string | 49 | 2 |
| `ink_color` | string | 0 | 1 |
| `proof_on_ctd_ink` | string | 57 | 2 |
| `blade_mfg` | string | 60 | 2 |
| `cylinder_division` | string | 0 | 1 |
| `paper_type` | string | 0 | 3 |
| `ink_type` | string | 0 | 3 |
| `direct_steam` | string | 25 | 2 |
| `solvent_type` | string | 55 | 3 |
| `type_on_cylinder` | string | 18 | 2 |
| `press_type` | string | 0 | 4 |
| ... 25 more columns | | | |

- [ ] Edge and labels look right. Notes:

## 23. `sibling-418208356668` (train)

- Kind: **sibling**. Edge: **SIBLING**. Labels: **-**
- A: Moneyball (`openml:41021`), 1232 rows x 15 cols. Recipe: recode_categories({'column': 'RankPlayoffs'})
- B: Moneyball (`openml:41021`), 867 rows x 15 cols. Recipe: sample_rows({'frac': 0.7041})

| A column | dtype | missing | distinct |
|---|---|---|---|
| `Team` | string | 0 | 39 |
| `League` | string | 0 | 2 |
| `Year` | int64 | 0 | 47 |
| `RS` | int64 | 0 | 374 |
| `RA` | int64 | 0 | 381 |
| `W` | uint8 | 0 | 63 |
| `OBP` | float64 | 0 | 87 |
| `SLG` | float64 | 0 | 162 |
| `BA` | float64 | 0 | 75 |
| `Playoffs` | string | 0 | 2 |
| `RankSeason` | string | 988 | 8 |
| `RankPlayoffs` | string | 988 | 5 |
| `G` | string | 0 | 8 |
| `OOBP` | float64 | 812 | 72 |
| `OSLG` | float64 | 812 | 112 |

| B column | dtype | missing | distinct |
|---|---|---|---|
| `Team` | string | 0 | 39 |
| `League` | string | 0 | 2 |
| `Year` | int64 | 0 | 47 |
| `RS` | int64 | 0 | 343 |
| `RA` | int64 | 0 | 345 |
| `W` | uint8 | 0 | 60 |
| `OBP` | float64 | 0 | 83 |
| `SLG` | float64 | 0 | 154 |
| `BA` | float64 | 0 | 70 |
| `Playoffs` | string | 0 | 2 |
| `RankSeason` | string | 698 | 7 |
| `RankPlayoffs` | string | 698 | 5 |
| `G` | string | 0 | 7 |
| `OOBP` | float64 | 556 | 68 |
| `OSLG` | float64 | 556 | 103 |

- [ ] Edge and labels look right. Notes:

## 24. `unrelated-207381466316` (train)

- Kind: **unrelated**. Edge: **UNRELATED**. Labels: **-**
- A: pumadyn32nh (`openml:44981`), 8192 rows x 33 cols. Recipe: round_numeric({'column': 'theta2', 'step': 1.0})
- B: pc3 (`openml:1050`), 1563 rows x 38 cols. Recipe: recode_categories({'column': 'CALL_PAIRS'}) -> scale_numeric({'column': 'HALSTEAD_CONTENT', 'factor': 0.453592})

| A column | dtype | missing | distinct |
|---|---|---|---|
| `theta1` | float64 | 0 | 8192 |
| `theta2` | float64 | 0 | 5 |
| `theta3` | float64 | 0 | 8191 |
| `theta4` | float64 | 0 | 8192 |
| `theta5` | float64 | 0 | 8192 |
| `theta6` | float64 | 0 | 8192 |
| `thetad1` | float64 | 0 | 8190 |
| `thetad2` | float64 | 0 | 8192 |
| `thetad3` | float64 | 0 | 8190 |
| `thetad4` | float64 | 0 | 8192 |
| `thetad5` | float64 | 0 | 8192 |
| `thetad6` | float64 | 0 | 8192 |
| `tau1` | float64 | 0 | 8192 |
| `tau2` | float64 | 0 | 8192 |
| `tau3` | float64 | 0 | 8192 |
| ... 18 more columns | | | |

| B column | dtype | missing | distinct |
|---|---|---|---|
| `LOC_BLANK` | uint8 | 0 | 54 |
| `BRANCH_COUNT` | float64 | 0 | 72 |
| `CALL_PAIRS` | string | 0 | 20 |
| `LOC_CODE_AND_COMMENT` | uint8 | 0 | 25 |
| `LOC_COMMENTS` | uint8 | 0 | 58 |
| `CONDITION_COUNT` | float64 | 0 | 69 |
| `CYCLOMATIC_COMPLEXITY` | float64 | 0 | 52 |
| `CYCLOMATIC_DENSITY` | float64 | 0 | 77 |
| `DECISION_COUNT` | float64 | 0 | 45 |
| `DECISION_DENSITY` | float64 | 0 | 52 |
| `DESIGN_COMPLEXITY` | uint8 | 0 | 33 |
| `DESIGN_DENSITY` | float64 | 0 | 78 |
| `EDGE_COUNT` | float64 | 0 | 126 |
| `ESSENTIAL_COMPLEXITY` | uint8 | 0 | 25 |
| `ESSENTIAL_DENSITY` | float64 | 0 | 61 |
| ... 23 more columns | | | |

- [ ] Edge and labels look right. Notes:

## 25. `false_friend-684608723435` (train)

- Kind: **false_friend**. Edge: **UNRELATED**. Labels: **-**
- A: Higgs (`openml:42769`), 20000 rows x 29 cols. Recipe: sample_rows({'frac': 0.02})
- B: Higgs (`openml:42769`), 20000 rows x 29 cols. Recipe: sample_rows({'frac': 0.02}) -> synthesize_like (independent values, same schema)

| A column | dtype | missing | distinct |
|---|---|---|---|
| `target` | string | 0 | 2 |
| `lepton_pT` | float64 | 0 | 8380 |
| `lepton_eta` | float64 | 0 | 4416 |
| `lepton_phi` | float64 | 0 | 6046 |
| `missing_energy_magnitude` | float64 | 0 | 19777 |
| `missing_energy_phi` | float64 | 0 | 19744 |
| `jet_1_pt` | float64 | 0 | 11163 |
| `jet_1_eta` | float64 | 0 | 4467 |
| `jet_1_phi` | float64 | 0 | 5926 |
| `jet_1_b-tag` | float64 | 0 | 3 |
| `jet_2_pt` | float64 | 0 | 9904 |
| `jet_2_eta` | float64 | 0 | 4667 |
| `jet_2_phi` | float64 | 0 | 6016 |
| `jet_2_b-tag` | float64 | 0 | 3 |
| `jet_3_pt` | float64 | 0 | 8188 |
| ... 14 more columns | | | |

| B column | dtype | missing | distinct |
|---|---|---|---|
| `target` | string | 0 | 2 |
| `lepton_pT` | float64 | 0 | 12471 |
| `lepton_eta` | float64 | 0 | 7858 |
| `lepton_phi` | float64 | 0 | 10343 |
| `missing_energy_magnitude` | float64 | 0 | 19551 |
| `missing_energy_phi` | float64 | 0 | 19698 |
| `jet_1_pt` | float64 | 0 | 14977 |
| `jet_1_eta` | float64 | 0 | 7506 |
| `jet_1_phi` | float64 | 0 | 10284 |
| `jet_1_b-tag` | float64 | 0 | 3 |
| `jet_2_pt` | float64 | 0 | 13900 |
| `jet_2_eta` | float64 | 0 | 7856 |
| `jet_2_phi` | float64 | 0 | 10399 |
| `jet_2_b-tag` | float64 | 0 | 3 |
| `jet_3_pt` | float64 | 0 | 12293 |
| ... 14 more columns | | | |

- [ ] Edge and labels look right. Notes:

## 26. `grandparent-067481078619` (train)

- Kind: **grandparent**. Edge: **PARENT_OF**. Labels: **RECODE, ROW_SUBSET**
- A: splice (`openml:46`), 3190 rows x 62 cols. Recipe: (root, unchanged)
- B: splice (`openml:46`), 1403 rows x 63 cols. Recipe: add_id_column({'name': 'row_id'}) -> sample_rows({'frac': 0.4399}) -> recode_categories({'column': 'attribute_24'})

| A column | dtype | missing | distinct |
|---|---|---|---|
| `Instance_name` | string | 0 | 3178 |
| `attribute_1` | string | 0 | 5 |
| `attribute_2` | string | 0 | 5 |
| `attribute_3` | string | 0 | 4 |
| `attribute_4` | string | 0 | 4 |
| `attribute_5` | string | 0 | 4 |
| `attribute_6` | string | 0 | 4 |
| `attribute_7` | string | 0 | 4 |
| `attribute_8` | string | 0 | 4 |
| `attribute_9` | string | 0 | 4 |
| `attribute_10` | string | 0 | 4 |
| `attribute_11` | string | 0 | 4 |
| `attribute_12` | string | 0 | 4 |
| `attribute_13` | string | 0 | 4 |
| `attribute_14` | string | 0 | 5 |
| ... 47 more columns | | | |

| B column | dtype | missing | distinct |
|---|---|---|---|
| `Instance_name` | string | 0 | 1400 |
| `attribute_1` | string | 0 | 5 |
| `attribute_2` | string | 0 | 4 |
| `attribute_3` | string | 0 | 4 |
| `attribute_4` | string | 0 | 4 |
| `attribute_5` | string | 0 | 4 |
| `attribute_6` | string | 0 | 4 |
| `attribute_7` | string | 0 | 4 |
| `attribute_8` | string | 0 | 4 |
| `attribute_9` | string | 0 | 4 |
| `attribute_10` | string | 0 | 4 |
| `attribute_11` | string | 0 | 4 |
| `attribute_12` | string | 0 | 4 |
| `attribute_13` | string | 0 | 4 |
| `attribute_14` | string | 0 | 4 |
| ... 48 more columns | | | |

- [ ] Edge and labels look right. Notes:

## 27. `merge-574239628150` (train)

- Kind: **merge**. Edge: **PARENT_OF**. Labels: **MERGE**
- A: Fashion-MNIST (`openml:40996`), 13054 rows x 785 cols. Recipe: sample_rows({'frac': 0.285714}) -> split_rows(test_frac=0.3473) -> train
- B: Fashion-MNIST (`openml:40996`), 19999 rows x 785 cols. Recipe: concat_rows of sample_rows({'frac': 0.285714}) -> split_rows(test_frac=0.3473) -> train + sample_rows({'frac': 0.285714}) -> split_rows(test_frac=0.3473) -> test

| A column | dtype | missing | distinct |
|---|---|---|---|
| `pixel1` | uint8 | 0 | 3 |
| `pixel2` | uint8 | 0 | 7 |
| `pixel3` | uint8 | 0 | 11 |
| `pixel4` | uint8 | 0 | 24 |
| `pixel5` | uint8 | 0 | 43 |
| `pixel6` | uint8 | 0 | 55 |
| `pixel7` | uint8 | 0 | 89 |
| `pixel8` | uint8 | 0 | 154 |
| `pixel9` | uint8 | 0 | 198 |
| `pixel10` | uint8 | 0 | 238 |
| `pixel11` | uint8 | 0 | 253 |
| `pixel12` | uint8 | 0 | 255 |
| `pixel13` | uint8 | 0 | 254 |
| `pixel14` | uint8 | 0 | 254 |
| `pixel15` | uint8 | 0 | 250 |
| ... 770 more columns | | | |

| B column | dtype | missing | distinct |
|---|---|---|---|
| `pixel1` | uint8 | 0 | 3 |
| `pixel2` | uint8 | 0 | 9 |
| `pixel3` | uint8 | 0 | 13 |
| `pixel4` | uint8 | 0 | 31 |
| `pixel5` | uint8 | 0 | 58 |
| `pixel6` | uint8 | 0 | 79 |
| `pixel7` | uint8 | 0 | 112 |
| `pixel8` | uint8 | 0 | 174 |
| `pixel9` | uint8 | 0 | 212 |
| `pixel10` | uint8 | 0 | 243 |
| `pixel11` | uint8 | 0 | 254 |
| `pixel12` | uint8 | 0 | 255 |
| `pixel13` | uint8 | 0 | 255 |
| `pixel14` | uint8 | 0 | 254 |
| `pixel15` | uint8 | 0 | 252 |
| ... 770 more columns | | | |

- [ ] Edge and labels look right. Notes:

## 28. `parent_child-263975996965` (train)

- Kind: **parent_child**. Edge: **PARENT_OF**. Labels: **COLUMN_SUBSET**
- A: fabert (`openml:41164`), 8237 rows x 801 cols. Recipe: (root, unchanged)
- B: fabert (`openml:41164`), 8237 rows x 617 cols. Recipe: drop_columns({'columns': ['V101', 'V106', 'V112', 'V121', 'V122', 'V128', 'V135', 'V139', 'V146', 'V150', 'V153', 'V167', 'V168', 'V17', 'V173', 'V174', 'V183', 'V186', 'V20', 'V200', 'V205', 'V207', 'V217', 'V22', 'V225', 'V226', 'V229', 'V23', 'V230', 'V231', 'V24', 'V242', 'V244', 'V245', 'V252', 'V253', 'V255', 'V260', 'V261', 'V267', 'V269', 'V270', 'V274', 'V276', 'V277', 'V28', 'V280', 'V282', 'V283', 'V288', 'V291', 'V293', 'V295', 'V303', 'V305', 'V308', 'V309', 'V314', 'V316', 'V323', 'V33', 'V335', 'V344', 'V350', 'V351', 'V353', 'V354', 'V356', 'V358', 'V367', 'V369', 'V374', 'V375', 'V379', 'V381', 'V401', 'V404', 'V407', 'V409', 'V41', 'V411', 'V419', 'V421', 'V427', 'V428', 'V441', 'V442', 'V444', 'V445', 'V461', 'V464', 'V473', 'V502', 'V504', 'V506', 'V510', 'V511', 'V515', 'V516', 'V521', 'V525', 'V526', 'V530', 'V533', 'V536', 'V540', 'V545', 'V548', 'V550', 'V561', 'V571', 'V577', 'V579', 'V580', 'V586', 'V587', 'V589', 'V590', 'V591', 'V593', 'V6', 'V602', 'V605', 'V606', 'V61', 'V612', 'V613', 'V618', 'V624', 'V630', 'V634', 'V635', 'V651', 'V656', 'V657', 'V658', 'V663', 'V664', 'V671', 'V682', 'V685', 'V689', 'V690', 'V698', 'V7', 'V70', 'V703', 'V704', 'V709', 'V71', 'V715', 'V72', 'V720', 'V721', 'V723', 'V724', 'V726', 'V728', 'V734', 'V736', 'V741', 'V747', 'V753', 'V755', 'V756', 'V757', 'V759', 'V764', 'V766', 'V769', 'V77', 'V773', 'V774', 'V782', 'V786', 'V79', 'V795', 'V797', 'V800', 'V81', 'V86', 'V88', 'V95', 'V98']})

| A column | dtype | missing | distinct |
|---|---|---|---|
| `class` | string | 0 | 7 |
| `V1` | float64 | 0 | 35 |
| `V2` | float64 | 0 | 8 |
| `V3` | float64 | 0 | 92 |
| `V4` | float64 | 0 | 15 |
| `V5` | float64 | 0 | 104 |
| `V6` | float64 | 0 | 26 |
| `V7` | float64 | 0 | 86 |
| `V8` | float64 | 0 | 144 |
| `V9` | float64 | 0 | 103 |
| `V10` | float64 | 0 | 50 |
| `V11` | float64 | 0 | 32 |
| `V12` | float64 | 0 | 39 |
| `V13` | float64 | 0 | 23 |
| `V14` | float64 | 0 | 122 |
| ... 786 more columns | | | |

| B column | dtype | missing | distinct |
|---|---|---|---|
| `class` | string | 0 | 7 |
| `V1` | float64 | 0 | 35 |
| `V2` | float64 | 0 | 8 |
| `V3` | float64 | 0 | 92 |
| `V4` | float64 | 0 | 15 |
| `V5` | float64 | 0 | 104 |
| `V8` | float64 | 0 | 144 |
| `V9` | float64 | 0 | 103 |
| `V10` | float64 | 0 | 50 |
| `V11` | float64 | 0 | 32 |
| `V12` | float64 | 0 | 39 |
| `V13` | float64 | 0 | 23 |
| `V14` | float64 | 0 | 122 |
| `V15` | float64 | 0 | 72 |
| `V16` | float64 | 0 | 29 |
| ... 602 more columns | | | |

- [ ] Edge and labels look right. Notes:

## 29. `sibling-116383988596` (train)

- Kind: **sibling**. Edge: **SIBLING**. Labels: **-**
- A: splice (`openml:46`), 769 rows x 62 cols. Recipe: integer_encode({'column': 'attribute_54', 'order': 'random'}) -> filter_rows({'column': 'attribute_7', 'keep_frac': 0.3351})
- B: splice (`openml:46`), 3190 rows x 62 cols. Recipe: recode_categories({'column': 'attribute_16'}) -> change_target({'target': 'Class', 'mode': 'binarize'})

| A column | dtype | missing | distinct |
|---|---|---|---|
| `Instance_name` | string | 0 | 765 |
| `attribute_1` | string | 0 | 4 |
| `attribute_2` | string | 0 | 4 |
| `attribute_3` | string | 0 | 4 |
| `attribute_4` | string | 0 | 4 |
| `attribute_5` | string | 0 | 4 |
| `attribute_6` | string | 0 | 4 |
| `attribute_7` | string | 0 | 1 |
| `attribute_8` | string | 0 | 4 |
| `attribute_9` | string | 0 | 4 |
| `attribute_10` | string | 0 | 4 |
| `attribute_11` | string | 0 | 4 |
| `attribute_12` | string | 0 | 4 |
| `attribute_13` | string | 0 | 4 |
| `attribute_14` | string | 0 | 5 |
| ... 47 more columns | | | |

| B column | dtype | missing | distinct |
|---|---|---|---|
| `Instance_name` | string | 0 | 3178 |
| `attribute_1` | string | 0 | 5 |
| `attribute_2` | string | 0 | 5 |
| `attribute_3` | string | 0 | 4 |
| `attribute_4` | string | 0 | 4 |
| `attribute_5` | string | 0 | 4 |
| `attribute_6` | string | 0 | 4 |
| `attribute_7` | string | 0 | 4 |
| `attribute_8` | string | 0 | 4 |
| `attribute_9` | string | 0 | 4 |
| `attribute_10` | string | 0 | 4 |
| `attribute_11` | string | 0 | 4 |
| `attribute_12` | string | 0 | 4 |
| `attribute_13` | string | 0 | 4 |
| `attribute_14` | string | 0 | 5 |
| ... 47 more columns | | | |

- [ ] Edge and labels look right. Notes:

## 30. `unrelated-488535507133` (train)

- Kind: **unrelated**. Edge: **UNRELATED**. Labels: **-**
- A: space_ga (`openml:45402`), 1322 rows x 6 cols. Recipe: drop_columns({'columns': ['education']}) -> sample_rows({'frac': 0.4257})
- B: abalone (`openml:44956`), 3001 rows x 9 cols. Recipe: sample_rows({'frac': 0.7185})

| A column | dtype | missing | distinct |
|---|---|---|---|
| `ln_votes_pop` | float64 | 0 | 1322 |
| `pop` | float64 | 0 | 1303 |
| `houses` | float64 | 0 | 1264 |
| `income` | float64 | 0 | 1321 |
| `xcoord` | float64 | 0 | 1322 |
| `ycoord` | float64 | 0 | 1322 |

| B column | dtype | missing | distinct |
|---|---|---|---|
| `sex` | string | 0 | 3 |
| `length` | float64 | 0 | 131 |
| `diameter` | float64 | 0 | 108 |
| `height` | float64 | 0 | 50 |
| `whole_weight` | float64 | 0 | 2004 |
| `shucked_weight` | float64 | 0 | 1358 |
| `cisvera_weight` | float64 | 0 | 825 |
| `shell_weight` | float64 | 0 | 803 |
| `rings` | uint8 | 0 | 27 |

- [ ] Edge and labels look right. Notes:

