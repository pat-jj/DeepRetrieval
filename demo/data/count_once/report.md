Queries: 2305

| source | nDCG@10 normal | nDCG@10 count_once | best step | val score (selection metric) | training steps |
|---|---|---|---|---|---|
| original | 0.3877 | 0.3877 | - | - | - |
| untrained | 0.2575 | 0.2579 | - | - | - |
| trained-normal | 0.3967 | 0.3970 | 1550 | 0.3743 (val/ndcg_normal) | 1751 |
| trained-count_once | 0.3961 | 0.3965 | 1350 | 0.3723 (val/ndcg_count_once) | 1751 |

Paired bootstrap 95% CI of the mean per-query difference, as written (b - a).

| comparison | scorer | mean diff | CI low | CI high |
|---|---|---|---|---|
| trained-count_once - trained-normal | nDCG@10 normal | -0.0006 | -0.0058 | +0.0047 |
| trained-count_once - trained-normal | nDCG@10 count_once | -0.0006 | -0.0059 | +0.0047 |
| trained-normal: normal - count_once | nDCG@10 | -0.0004 | -0.0014 | +0.0006 |
| trained-count_once: normal - count_once | nDCG@10 | -0.0004 | -0.0014 | +0.0006 |
| untrained - original | nDCG@10 normal | -0.1302 | -0.1440 | -0.1164 |
| untrained - original | nDCG@10 count_once | -0.1298 | -0.1436 | -0.1160 |

| source | mean_n_terms | mean_n_unique_terms | repeat_ratio | any_repeat_rate | format_error_rate | mean_think_chars |
|---|---|---|---|---|---|---|
| original | 5.22 | 5.15 | 0.012 | 0.052 | 0.000 | - |
| untrained | 6.63 | 5.65 | 0.148 | 0.417 | 0.013 | 579.3 |
| trained-normal | 4.04 | 3.99 | 0.012 | 0.043 | 0.000 | 182.8 |
| trained-count_once | 3.85 | 3.81 | 0.011 | 0.037 | 0.000 | 253.2 |

repeat_ratio here is pooled over terms: repeated term occurrences over all term occurrences of a source's valid rewrites. Training logs rewrite/repeat_ratio as the per-query mean of 1 - unique/total, which weights short and long queries equally, so the two need not match. mean_think_chars is the mean length in characters of the stripped reasoning before </think>, over rewrites without a format error.

Reproducibility

Bootstrap: 10000 resamples, seed 0

| source | training config sha256 | seeds | training git sha |
|---|---|---|---|
| trained-normal | 2e26cbbc868a074b34d46afa3f0f74b415da312e177c074bc2aa11cda9e7d477 | run_seed=1234, split_seed=1234 | f1de00e37fc412b918fd27f35648e4cf1a05d4dd |
| trained-count_once | 2e26cbbc868a074b34d46afa3f0f74b415da312e177c074bc2aa11cda9e7d477 | run_seed=1234, split_seed=1234 | f1de00e37fc412b918fd27f35648e4cf1a05d4dd |
