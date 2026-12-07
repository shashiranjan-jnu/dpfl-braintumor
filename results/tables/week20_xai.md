Primary-set Figshare tumour images with masks: 504 images, 35 persons.

| Arm | n | Val bal. acc. | Bal. acc. (primary) | IoU best | IoU avg 1 / 5 / 10 | Avg 10 minus best (95% CI) | Consistency (3 / 5 seeds) | Per-patient eps (single / multi unit) |
|---|---|---|---|---|---|---|---|---|
| record eps 1 | 5 | 0.657 | 0.621 | 0.042 | 0.047 / 0.047 / 0.047 | +0.005 (+0.001 to +0.008) | 0.433 / 0.373 | 380.96 / 1164.57 |
| record eps 3 | 5 | 0.746 | 0.727 | 0.043 | 0.045 / 0.045 / 0.045 | +0.002 (-0.001 to +0.006) | 0.429 / 0.356 | 2321.03 / 7605.14 |
| record eps 8 | 5 | 0.779 | 0.757 | 0.065 | 0.065 / 0.065 / 0.065 | +0.000 (-0.003 to +0.003) | 0.577 / 0.536 | 11144.67 / 37101.29 |
| patient eps 16 | 5 | 0.743 | 0.741 | 0.034 | 0.035 / 0.035 / 0.035 | +0.001 (-0.001 to +0.004) | 0.316 / 0.293 | 14.80 / 103.50 |
| patient eps 32 | 5 | 0.802 | 0.790 | 0.052 | 0.054 / 0.054 / 0.054 | +0.002 (-0.000 to +0.005) | 0.388 / 0.378 | 29.57 / 226.43 |
| patient eps 64 | 5 | 0.817 | 0.805 | 0.059 | 0.061 / 0.061 / 0.061 | +0.003 (+0.000 to +0.005) | 0.447 / 0.437 | 59.22 / 460.06 |
| slice cap m 2 (per-patient eps 32) | 5 | 0.688 | 0.659 | 0.037 | 0.041 / 0.041 / 0.041 | +0.004 (+0.002 to +0.006) | 0.366 / 0.307 | 32.00 / 276.60 |
| FedAvg record eps 8 | 5 | 0.763 | 0.743 | 0.044 | 0.050 / 0.050 / 0.050 | +0.006 (+0.003 to +0.009) | 0.459 / 0.378 | 11144.67 / 37101.29 |

Matched comparisons (DP minus control, bootstrap over persons; TOST margin 0.05, matching tolerance 0.01 on validation balanced accuracy):

| Arm | Control | Metric | Match | Val gap | Control bal. acc. | Difference (90% CI) | p (Holm) | Equivalent |
|---|---|---|---|---|---|---|---|---|
| record eps 1 | early stopping | iou | rounds 3 14 1 | +0.015 * | 0.689 | -0.012 (-0.019 to -0.006) | 0.004 | yes |
| record eps 1 | early stopping | consistency | rounds 3 14 1 | +0.015 * | 0.689 | -0.138 (-0.166 to -0.107) | 0 | no |
| record eps 1 | data fraction | iou | fraction 0.12 | +0.086 * | 0.729 | -0.016 (-0.023 to -0.009) | 0 | yes |
| record eps 1 | data fraction | consistency | fraction 0.12 | +0.086 * | 0.729 | -0.166 (-0.202 to -0.127) | 0 | no |
| record eps 3 | early stopping | iou | rounds 5 2 5 | -0.008 | 0.716 | -0.018 (-0.023 to -0.014) | 0 | yes |
| record eps 3 | early stopping | consistency | rounds 5 2 5 | -0.008 | 0.716 | -0.159 (-0.189 to -0.129) | 0 | no |
| record eps 3 | data fraction | iou | fraction 0.12 | -0.003 | 0.729 | -0.015 (-0.020 to -0.010) | 0 | yes |
| record eps 3 | data fraction | consistency | fraction 0.12 | -0.003 | 0.729 | -0.170 (-0.197 to -0.143) | 0 | no |
| record eps 8 | early stopping | iou | rounds 11 9 4 | +0.006 | 0.759 | -0.004 (-0.010 to +0.002) | 0.3 | yes |
| record eps 8 | early stopping | consistency | rounds 11 9 4 | +0.006 | 0.759 | -0.069 (-0.095 to -0.044) | 0 | no |
| record eps 8 | data fraction | iou | fraction 0.25 | +0.026 * | 0.800 | +0.001 (-0.006 to +0.008) | 0.88 | yes |
| record eps 8 | data fraction | consistency | fraction 0.25 | +0.026 * | 0.800 | -0.058 (-0.084 to -0.034) | 0 | no |
| patient eps 16 | early stopping | iou | rounds 5 2 5 | -0.006 | 0.716 | -0.028 (-0.033 to -0.023) | 0 | yes |
| patient eps 16 | early stopping | consistency | rounds 5 2 5 | -0.006 | 0.716 | -0.271 (-0.294 to -0.244) | 0 | no |
| patient eps 16 | data fraction | iou | fraction 0.12 | -0.001 | 0.729 | -0.024 (-0.030 to -0.019) | 0 | yes |
| patient eps 16 | data fraction | consistency | fraction 0.12 | -0.001 | 0.729 | -0.282 (-0.309 to -0.253) | 0 | no |
| patient eps 32 | early stopping | iou | rounds 9 3 6 | +0.004 | 0.787 | -0.014 (-0.020 to -0.007) | 0.004 | yes |
| patient eps 32 | early stopping | consistency | rounds 9 3 6 | +0.004 | 0.787 | -0.242 (-0.263 to -0.222) | 0 | no |
| patient eps 32 | data fraction | iou | fraction 0.25 | +0.003 | 0.800 | -0.011 (-0.020 to -0.003) | 0.069 | yes |
| patient eps 32 | data fraction | consistency | fraction 0.25 | +0.003 | 0.800 | -0.248 (-0.283 to -0.213) | 0 | no |
| patient eps 64 | early stopping | iou | rounds 9 7 9 | -0.001 | 0.783 | -0.010 (-0.016 to -0.005) | 0.004 | yes |
| patient eps 64 | early stopping | consistency | rounds 9 7 9 | -0.001 | 0.783 | -0.193 (-0.225 to -0.165) | 0 | no |
| patient eps 64 | data fraction | iou | fraction 0.25 | -0.012 * | 0.800 | -0.005 (-0.014 to +0.005) | 0.88 | yes |
| patient eps 64 | data fraction | consistency | fraction 0.25 | -0.012 * | 0.800 | -0.189 (-0.232 to -0.149) | 0 | no |
| slice cap m 2 (per-patient eps 32) | early stopping | iou | rounds 3 1 1 | -0.017 * | 0.673 | -0.012 (-0.018 to -0.007) | 0 | yes |
| slice cap m 2 (per-patient eps 32) | early stopping | consistency | rounds 3 1 1 | -0.017 * | 0.673 | -0.188 (-0.211 to -0.160) | 0 | no |
| slice cap m 2 (per-patient eps 32) | data fraction | iou | fraction 0.12 | +0.054 * | 0.729 | -0.021 (-0.027 to -0.016) | 0 | yes |
| slice cap m 2 (per-patient eps 32) | data fraction | consistency | fraction 0.12 | +0.054 * | 0.729 | -0.233 (-0.264 to -0.200) | 0 | no |
| FedAvg record eps 8 | early stopping | iou | rounds 11 4 7 | +0.010 | 0.753 | -0.024 (-0.030 to -0.018) | 0 | yes |
| FedAvg record eps 8 | early stopping | consistency | rounds 11 4 7 | +0.010 | 0.753 | -0.178 (-0.211 to -0.145) | 0 | no |
| FedAvg record eps 8 | data fraction | iou | fraction 0.12 | -0.021 * | 0.729 | -0.014 (-0.020 to -0.008) | 0 | yes |
| FedAvg record eps 8 | data fraction | consistency | fraction 0.12 | -0.021 * | 0.729 | -0.140 (-0.156 to -0.120) | 0 | no |

* matching gap above the tolerance.

Pareto set (maximise balanced accuracy, IoU and consistency at per-patient epsilon within the budget, single-unit patients):

| Budget | Arm | Per-patient eps | Bal. acc. | IoU | Consistency | LiRA patient AUC | Pareto-optimal |
|---|---|---|---|---|---|---|---|
| 16 | patient eps 16 | 14.80 | 0.741 | 0.034 | 0.316 | 0.492 | yes |
| 32 | patient eps 16 | 14.80 | 0.741 | 0.034 | 0.316 | 0.492 | no |
| 32 | patient eps 32 | 29.57 | 0.790 | 0.052 | 0.388 | nan | yes |
| 32 | slice cap m 2 (per-patient eps 32) | 32.00 | 0.659 | 0.037 | 0.366 | 0.427 | no |
