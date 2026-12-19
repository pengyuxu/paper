| Split | Method | Acc | Bal | MacF1 | PrecM | RecM | F1w |
|---|---|---|---|---|---|---|---|
| val | identity | 0.9323 | 0.8668 | 0.8628 | 0.8758 | 0.8668 | 0.9308 |
| val | tta25_meanlogit | 0.9466 | 0.8840 | 0.8847 | 0.9037 | 0.8840 | 0.9451 |
| test | identity | 0.9333 | 0.8918 | 0.8988 | 0.9191 | 0.8918 | 0.9305 |
| test | tta25_meanlogit | 0.9445 | 0.9014 | 0.9047 | 0.9240 | 0.9014 | 0.9417 |

cache: v3_noSynth_s2__best_model__tta25_{val,test}.npz (25 views = identity + 24 cube rotations, mean-logit, FPS pass 0 fixed)
