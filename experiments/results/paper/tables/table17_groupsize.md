| Group (train-set size) | Condition | #classes | #test obj | Acc | Group BalAcc |
|---|---|---|---|---|---|
| rare | v3_single | 25 | 25 | 0.7200 | 0.7188 |
| rare | v3_K25 | 25 | 25 | 0.7200 | 0.7188 |
| rare | final | 25 | 25 | 0.6800 | 0.6875 |
| small | v3_single | 23 | 162 | 0.9198 | 0.9141 |
| small | v3_K25 | 23 | 162 | 0.9074 | 0.9014 |
| small | final | 23 | 162 | 0.8827 | 0.8883 |
| medium | v3_single | 42 | 961 | 0.9334 | 0.9151 |
| medium | v3_K25 | 42 | 961 | 0.9376 | 0.9199 |
| medium | final | 42 | 961 | 0.9282 | 0.9114 |
| large | v3_single | 7 | 1163 | 0.9415 | 0.8903 |
| large | v3_K25 | 7 | 1163 | 0.9475 | 0.8912 |
| large | final | 7 | 1163 | 0.9527 | 0.8919 |

groups by train_set_2.csv class sizes (all 9244 rows): rare<=10, small 11-50, medium 51-200, large >200. Conditions: v3 first42_K1 single draw, v3 seeded42 K=25 (probability-space aggregate), Final frozen panel v5_s2_swa K25 + dzd_c1 + fpfh_c2 w=(2,2,2) tau=(1,.5,1). Group BalAcc = mean per-class recall over test-present classes in the group.
