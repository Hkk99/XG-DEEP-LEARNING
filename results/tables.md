### main_men_test

| model | params | seeds | logloss | brier | auc | ece |
|---|---|---|---|---|---|---|
| Logistic regression | 11 | 1 | 0.3029 | 0.0884 | 0.778 | 0.0144 |
| MLP (no positions) | 18,049 | 5 | 0.3008 ± 0.0002 | 0.0880 ± 0.0000 | 0.781 ± 0.001 | 0.0144 ± 0.0011 |
| CNN | 16,929 | 5 | 0.2946 ± 0.0018 | 0.0853 ± 0.0006 | 0.788 ± 0.004 | 0.0138 ± 0.0027 |
| Set model (Transformer) | 19,745 | 5 | 0.2891 ± 0.0016 | 0.0847 ± 0.0005 | 0.800 ± 0.003 | 0.0113 ± 0.0014 |
| StatsBomb xG | – | 1 | 0.2768 | 0.0804 | 0.821 | 0.0187 |

### transfer_women_test

| model | trained on | seeds | logloss | auc | ece |
|---|---|---|---|---|---|
| Logistic regression | men | 1 | 0.3148 | 0.737 | 0.0156 |
| Logistic regression | women | 1 | 0.3133 | 0.734 | 0.0133 |
| MLP (no positions) | men | 5 | 0.3147 ± 0.0006 | 0.740 ± 0.001 | 0.0219 ± 0.0024 |
| MLP (no positions) | women | 5 | 0.3132 ± 0.0006 | 0.737 ± 0.001 | 0.0176 ± 0.0025 |
| CNN | men | 5 | 0.3134 ± 0.0026 | 0.746 ± 0.005 | 0.0168 ± 0.0020 |
| CNN | women | 5 | 0.3119 ± 0.0026 | 0.748 ± 0.004 | 0.0175 ± 0.0082 |
| Set model (Transformer) | men | 5 | 0.3055 ± 0.0024 | 0.760 ± 0.005 | 0.0139 ± 0.0017 |
| Set model (Transformer) | women | 5 | 0.3028 ± 0.0029 | 0.765 ± 0.005 | 0.0161 ± 0.0010 |
| StatsBomb xG | StatsBomb (proprietary) | 1 | 0.2916 | 0.787 | 0.0211 |

### robustness_men_test

| model | train fraction | seeds | logloss | auc |
|---|---|---|---|---|
| MLP (no positions) | 0.25 | 5 | 0.3022 ± 0.0008 | 0.778 ± 0.002 |
| MLP (no positions) | 0.5 | 5 | 0.3016 ± 0.0005 | 0.780 ± 0.001 |
| MLP (no positions) | 1.0 | 5 | 0.3008 ± 0.0002 | 0.781 ± 0.001 |
| CNN | 0.25 | 5 | 0.3071 ± 0.0082 | 0.762 ± 0.021 |
| CNN | 0.5 | 5 | 0.2983 ± 0.0034 | 0.782 ± 0.007 |
| CNN | 1.0 | 5 | 0.2946 ± 0.0018 | 0.788 ± 0.004 |
| Set model (Transformer) | 0.25 | 5 | 0.2960 ± 0.0031 | 0.787 ± 0.008 |
| Set model (Transformer) | 0.5 | 5 | 0.2907 ± 0.0027 | 0.798 ± 0.006 |
| Set model (Transformer) | 1.0 | 5 | 0.2891 ± 0.0016 | 0.800 ± 0.003 |

### study_set_val

| setting | seeds | val logloss | val auc | val ece | epochs to best | train time (s) |
|---|---|---|---|---|---|---|
| baseline (no weighting, no mirror) | 5 | 0.2744 ± 0.0013 | 0.788 ± 0.002 | 0.0097 ± 0.0023 | 31.0 ± 13.8 | 319 ± 109 |
| pos_weight = 9 | 5 | 0.5061 ± 0.0141 | 0.767 ± 0.020 | 0.2641 ± 0.0121 | 6.4 ± 6.2 | 117 ± 44 |
| mirror augmentation | 5 | 0.2732 ± 0.0019 | 0.792 ± 0.002 | 0.0112 ± 0.0021 | 36.8 ± 16.2 | 261 ± 69 |
| DeepSets encoder | 5 | 0.2733 ± 0.0009 | 0.790 ± 0.002 | 0.0085 ± 0.0019 | 43.0 ± 10.5 | 38 ± 8 |

### significance

| test set | trained on | comparison | seeds | mean difference | t | Welch p |
|---|---|---|---|---|---|---|
| men | men | Set model (Transformer) vs MLP (no positions) | 5 vs 5 | -0.0117 | -16.30 | 7.2e-05 |
| men | men | CNN vs MLP (no positions) | 5 vs 5 | -0.0062 | -7.62 | 1.5e-03 |
| men | men | Set model (Transformer) vs CNN | 5 vs 5 | -0.0055 | -5.08 | 1.0e-03 |
| women | men | Set model (Transformer) vs MLP (no positions) | 5 vs 5 | -0.0092 | -8.28 | 7.3e-04 |
| women | men | CNN vs MLP (no positions) | 5 vs 5 | -0.0013 | -1.07 | 3.4e-01 |
| women | men | Set model (Transformer) vs CNN | 5 vs 5 | -0.0079 | -4.95 | 1.1e-03 |
| women | women | Set model (Transformer) vs MLP (no positions) | 5 vs 5 | -0.0104 | -7.99 | 9.7e-04 |
| women | women | CNN vs MLP (no positions) | 5 vs 5 | -0.0013 | -1.09 | 3.3e-01 |
| women | women | Set model (Transformer) vs CNN | 5 vs 5 | -0.0091 | -5.31 | 7.4e-04 |
