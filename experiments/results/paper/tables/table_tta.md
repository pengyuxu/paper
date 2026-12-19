| Split | Method | Acc | Bal | MacF1 | PrecM | RecM | F1w |
|---|---|---|---|---|---|---|---|
| val | identity | 0.9323 | 0.8844 | 0.8694 | 0.8720 | 0.8844 | 0.9319 |
| val | tta25_meanlogit | 0.9372 | 0.8978 | 0.8882 | 0.8905 | 0.8978 | 0.9367 |
| test | identity | 0.9329 | 0.8812 | 0.8835 | 0.8938 | 0.8812 | 0.9312 |
| test | tta25_meanlogit | 0.9429 | 0.8908 | 0.8976 | 0.9150 | 0.8908 | 0.9406 |

cache: v3_noSynth_s2__best_model__tta25_{val,test}.npz (25 views = identity + 24 cube rotations, mean-logit, FPS pass 0 fixed)
