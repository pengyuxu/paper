| Group (train-set size) | Condition | #classes | #test obj | Acc | Group BalAcc |
|---|---|---|---|---|---|
| rare | v3_single | 27 | 32 | 0.8125 | 0.8222 |
| rare | v3_K25 | 27 | 32 | 0.8125 | 0.8222 |
| rare | final | 27 | 32 | 0.7500 | 0.7222 |
| small | v3_single | 23 | 162 | 0.9012 | 0.9061 |
| small | v3_K25 | 23 | 162 | 0.9136 | 0.9137 |
| small | final | 23 | 162 | 0.8889 | 0.8920 |
| medium | v3_single | 42 | 951 | 0.9369 | 0.9183 |
| medium | v3_K25 | 42 | 951 | 0.9369 | 0.9193 |
| medium | final | 42 | 951 | 0.9317 | 0.9128 |
| large | v3_single | 7 | 1163 | 0.9501 | 0.8986 |
| large | v3_K25 | 7 | 1163 | 0.9570 | 0.9064 |
| large | final | 7 | 1163 | 0.9544 | 0.9000 |

groups by train_set_2.csv class sizes (all 9244 rows): rare<=10, small 11-50, medium 51-200, large >200. Conditions: v3 first42_K1 single draw, v3 seeded42 K=25 (probability-space aggregate), Final frozen panel v5_s2_swa K25 + dzd_c1 + fpfh_c2 w=(2,2,2) tau=(1,.5,1). Group BalAcc = mean per-class recall over test-present classes in the group.
