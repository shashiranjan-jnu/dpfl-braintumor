| Family | Reference | Arm | Reference mean | Arm mean | Difference | 95% CI | p | p (Holm) |
|---|---|---|---|---|---|---|---|---|
| slice cap vs patient sampling, per-patient eps 32 | patient sampling, eps 32 (k_max 32 data) | slice cap m 1, sigma 6.2604 (k_max 32 data) | 0.784 | 0.632 | -0.152 | -0.203 to -0.101 | 0.000193 | 0.000452 |
| slice cap vs patient sampling, per-patient eps 32 | patient sampling, eps 32 (k_max 32 data) | slice cap m 2, sigma 11.7333 (k_max 32 data) | 0.784 | 0.659 | -0.125 | -0.175 to -0.076 | 0.000747 | 0.000747 |
| slice cap vs patient sampling, per-patient eps 32 | patient sampling, eps 32 (k_max 32 data) | slice cap m 4, sigma 18.4543 (k_max 32 data) | 0.784 | 0.597 | -0.188 | -0.238 to -0.137 | 5.19e-05 | 0.000259 |
| slice cap vs patient sampling, per-patient eps 32 | patient sampling, eps 32 (k_max 32 data) | slice cap m 8, sigma 20.7770 (k_max 32 data) | 0.784 | 0.575 | -0.210 | -0.258 to -0.161 | 0.000151 | 0.000452 |
| slice cap vs patient sampling, per-patient eps 32 | patient sampling, eps 32 (k_max 32 data) | record level, sigma 20.8133 (k_max 32 data) | 0.784 | 0.577 | -0.207 | -0.256 to -0.159 | 7.47e-05 | 0.000299 |
| record eps 8 vs patient sampling | record level, eps 8 | patient sampling, eps 16 | 0.757 | 0.743 | -0.013 | -0.083 to +0.056 | 0.64 | 0.64 |
| record eps 8 vs patient sampling | record level, eps 8 | patient sampling, eps 32 | 0.757 | 0.792 | +0.035 | -0.010 to +0.079 | 0.106 | 0.211 |
| record eps 8 vs patient sampling | record level, eps 8 | patient sampling, eps 64 | 0.757 | 0.804 | +0.047 | +0.013 to +0.081 | 0.0133 | 0.0398 |

Balanced accuracy on the primary test set, seeds 1 to 5 per arm, Welch t-test, Welch-Satterthwaite 95% CI of the difference, Holm within each family.
