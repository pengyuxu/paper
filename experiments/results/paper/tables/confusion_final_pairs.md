# Final-panel per-class / confusion analysis (test split)

## Weakest classes by recall
| class | group | n | recall | precision | f1 |
|---|---|---|---|---|---|
| 78 | rare | 1 | 0.000 | 0.000 | 0.000 |
| 36 | rare | 2 | 0.000 | 0.000 | 0.000 |
| 73 | rare | 1 | 0.000 | 0.000 | 0.000 |
| 20 | rare | 2 | 0.000 | 0.000 | 0.000 |
| 80 | medium | 14 | 0.357 | 0.833 | 0.500 |
| 34 | medium | 19 | 0.421 | 0.667 | 0.516 |
| 23 | rare | 2 | 0.500 | 1.000 | 0.667 |
| 65 | rare | 2 | 0.500 | 1.000 | 0.667 |
| 93 | medium | 15 | 0.533 | 0.889 | 0.667 |
| 31 | small | 8 | 0.625 | 1.000 | 0.769 |

## Top directed confusion pairs (true -> pred : count)
| true -> pred | count | reverse count |
|---|---|---|
| 61 -> 90 | 13 | 1 |
| 70 -> 56 | 11 | 4 |
| 34 -> 56 | 11 | 3 |
| 14 -> 86 | 11 | 7 |
| 86 -> 14 | 7 | 11 |
| 93 -> 70 | 6 | 1 |
| 40 -> 14 | 6 | 1 |
| 80 -> 70 | 5 | 1 |
| 80 -> 56 | 4 | 0 |
| 79 -> 56 | 4 | 1 |
| 56 -> 70 | 4 | 11 |
| 32 -> 9 | 4 | 1 |
| 56 -> 34 | 3 | 11 |
| 43 -> 41 | 3 | 0 |
| 31 -> 14 | 3 | 0 |

sources: perclass_final.csv, confusion_final.csv (97x97, rows=true cols=pred); Final panel predictions from v5_s2__swa_model__seeded42_K25 + dzd_c1 + fpfh_c2, w=(2,2,2) tau=(1,.5,1).
