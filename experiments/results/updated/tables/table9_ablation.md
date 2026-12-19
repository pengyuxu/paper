| Block | Run | Split | Acc | Bal | MacF1 | PrecM | RecM | F1w |
|---|---|---|---|---|---|---|---|---|
| standalone | v3_noSynth_s2 | val | 0.9460 | 0.8909 | 0.8902 | 0.9058 | 0.8909 | 0.9448 |
| standalone | v3_noSynth_s2 | test | 0.9437 | 0.8975 | 0.9026 | 0.9237 | 0.8975 | 0.9409 |
| frozen_fusion | v3_noSynth_s2 | val | 0.9471 | 0.9007 | 0.8976 | 0.9085 | 0.9007 | 0.9451 |
| frozen_fusion | v3_noSynth_s2 | test | 0.9376 | 0.8728 | 0.8853 | 0.9136 | 0.8728 | 0.9341 |
| standalone | abl_focalg2_s2 | val | 0.9411 | 0.8888 | 0.8853 | 0.9009 | 0.8888 | 0.9399 |
| standalone | abl_focalg2_s2 | test | 0.9424 | 0.8937 | 0.9012 | 0.9237 | 0.8937 | 0.9401 |
| frozen_fusion | abl_focalg2_s2 | val | 0.9411 | 0.8839 | 0.8852 | 0.9032 | 0.8839 | 0.9394 |
| frozen_fusion | abl_focalg2_s2 | test | 0.9337 | 0.8626 | 0.8728 | 0.8975 | 0.8626 | 0.9303 |
| standalone | abl_noCutMix_s2 | val | 0.9389 | 0.8882 | 0.8834 | 0.8911 | 0.8882 | 0.9381 |
| standalone | abl_noCutMix_s2 | test | 0.9480 | 0.9067 | 0.9154 | 0.9338 | 0.9067 | 0.9462 |
| frozen_fusion | abl_noCutMix_s2 | val | 0.9405 | 0.8730 | 0.8683 | 0.8755 | 0.8730 | 0.9388 |
| frozen_fusion | abl_noCutMix_s2 | test | 0.9341 | 0.8660 | 0.8735 | 0.8941 | 0.8660 | 0.9302 |
| standalone | abl_cbbeta_s2 | val | 0.8827 | 0.8318 | 0.8259 | 0.8437 | 0.8318 | 0.8793 |
| standalone | abl_cbbeta_s2 | test | 0.8882 | 0.8717 | 0.8685 | 0.8857 | 0.8717 | 0.8832 |
| frozen_fusion | abl_cbbeta_s2 | val | 0.9135 | 0.8434 | 0.8423 | 0.8645 | 0.8434 | 0.9098 |
| frozen_fusion | abl_cbbeta_s2 | test | 0.9129 | 0.8469 | 0.8518 | 0.8735 | 0.8469 | 0.9078 |

caches: deep/<run>__best_model__seeded42_K25_{val,test}.npz (MC-FPS K=25, probability-space aggregation); descriptors dzd_c1/fpfh_c2; frozen fusion w=(2,2,2) tau=(1.0,0.5,1.0). NOTE: ablation runs use best_model checkpoints (no swa K25 dump produced).
