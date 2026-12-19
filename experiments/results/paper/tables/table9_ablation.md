| Block | Run | Split | Acc | Bal | MacF1 | PrecM | RecM | F1w |
|---|---|---|---|---|---|---|---|---|
| standalone | v3_noSynth_s2 | val | 0.9394 | 0.8986 | 0.8884 | 0.8914 | 0.8986 | 0.9387 |
| standalone | v3_noSynth_s2 | test | 0.9381 | 0.8762 | 0.8808 | 0.8971 | 0.8762 | 0.9354 |
| frozen_fusion | v3_noSynth_s2 | val | 0.9460 | 0.8992 | 0.8941 | 0.8999 | 0.8992 | 0.9451 |
| frozen_fusion | v3_noSynth_s2 | test | 0.9364 | 0.8654 | 0.8732 | 0.8971 | 0.8654 | 0.9328 |
| standalone | abl_focalg2_s2 | val | 0.9405 | 0.8733 | 0.8712 | 0.8900 | 0.8733 | 0.9392 |
| standalone | abl_focalg2_s2 | test | 0.9368 | 0.8838 | 0.8889 | 0.9068 | 0.8838 | 0.9350 |
| frozen_fusion | abl_focalg2_s2 | val | 0.9372 | 0.8784 | 0.8804 | 0.8988 | 0.8784 | 0.9347 |
| frozen_fusion | abl_focalg2_s2 | test | 0.9325 | 0.8590 | 0.8694 | 0.8932 | 0.8590 | 0.9291 |
| standalone | abl_noCutMix_s2 | val | 0.9455 | 0.9073 | 0.9051 | 0.9178 | 0.9073 | 0.9449 |
| standalone | abl_noCutMix_s2 | test | 0.9450 | 0.8951 | 0.8972 | 0.9116 | 0.8951 | 0.9426 |
| frozen_fusion | abl_noCutMix_s2 | val | 0.9416 | 0.8709 | 0.8689 | 0.8834 | 0.8709 | 0.9397 |
| frozen_fusion | abl_noCutMix_s2 | test | 0.9355 | 0.8690 | 0.8776 | 0.8987 | 0.8690 | 0.9321 |
| standalone | abl_cbbeta_s2 | val | 0.8860 | 0.8400 | 0.8358 | 0.8539 | 0.8400 | 0.8814 |
| standalone | abl_cbbeta_s2 | test | 0.8949 | 0.8653 | 0.8628 | 0.8754 | 0.8653 | 0.8917 |
| frozen_fusion | abl_cbbeta_s2 | val | 0.9196 | 0.8376 | 0.8392 | 0.8627 | 0.8376 | 0.9168 |
| frozen_fusion | abl_cbbeta_s2 | test | 0.9143 | 0.8402 | 0.8476 | 0.8704 | 0.8402 | 0.9103 |

caches: deep/<run>__best_model__seeded42_K25_{val,test}.npz (MC-FPS K=25, probability-space aggregation); descriptors dzd_c1/fpfh_c2; frozen fusion w=(2,2,2) tau=(1.0,0.5,1.0). NOTE: ablation runs use best_model checkpoints (no swa K25 dump produced).
