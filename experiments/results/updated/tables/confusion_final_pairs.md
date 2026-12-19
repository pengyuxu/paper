# Final-panel per-class / confusion analysis (test split)

## Weakest classes by recall
| class | group | n | recall | precision | f1 |
|---|---|---|---|---|---|
| 78 | rare | 1 | 0.000 | 0.000 | 0.000 |
| 20 | rare | 2 | 0.000 | 0.000 | 0.000 |
| 36 | rare | 2 | 0.000 | 0.000 | 0.000 |
| 73 | rare | 1 | 0.000 | 0.000 | 0.000 |
| 80 | medium | 14 | 0.286 | 0.500 | 0.364 |
| 34 | medium | 19 | 0.368 | 0.778 | 0.500 |
| 65 | rare | 2 | 0.500 | 1.000 | 0.667 |
| 23 | rare | 2 | 0.500 | 1.000 | 0.667 |
| 93 | medium | 15 | 0.533 | 1.000 | 0.696 |
| 39 | small | 5 | 0.600 | 0.600 | 0.600 |

## Top directed confusion pairs (true -> pred : count)
| true -> pred | count | reverse count |
|---|---|---|
| 34 -> 56 | 12 | 2 |
| 61 -> 90 | 11 | 1 |
| 14 -> 86 | 10 | 8 |
| 86 -> 14 | 8 | 10 |
| 80 -> 70 | 8 | 3 |
| 70 -> 56 | 8 | 7 |
| 56 -> 70 | 7 | 8 |
| 40 -> 14 | 6 | 1 |
| 93 -> 70 | 5 | 0 |
| 79 -> 56 | 3 | 1 |
| 70 -> 80 | 3 | 8 |
| 43 -> 41 | 3 | 0 |
| 32 -> 22 | 3 | 0 |
| 32 -> 9 | 3 | 1 |
| 21 -> 64 | 3 | 1 |

sources: perclass_final.csv, confusion_final.csv (99x99, rows=true cols=pred); Final panel predictions from v5_s2__swa_model__seeded42_K25 + dzd_c1 + fpfh_c2, w=(2,2,2) tau=(1,.5,1).
