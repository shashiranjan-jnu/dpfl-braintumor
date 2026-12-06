| Configuration | Runs | AUC mean (range) | Correct / guesses (k = 10) | 95% lower bound on eps | Bound at k = 5 | Bound at k = 20 |
|---|---|---|---|---|---|---|
| Central, no DP | 5 | 0.864 (0.842 to 0.916) | 96 / 100 | 2.32 | 2.30 | 2.32 |
| Central, record eps 8 | 5 | 0.610 (0.562 to 0.653) | 65 / 100 | 0.26 | 0.00 | 0.30 |
| Central, patient eps 16 | 5 | 0.559 (0.488 to 0.597) | 58 / 100 | 0.00 | 0.00 | 0.08 |
| FedAvg natural3, weight noise 0.003 | 5 | 0.656 (0.613 to 0.697) | 75 / 100 | 0.70 | 0.88 | 0.39 |

One-run audit with 100 synthetic canary patients per run (4 slices, random label, inclusion probability 1/2), guesses pooled over the runs of a configuration. The bound for k = 10 was fixed before any run; k = 5 and 20 are a sensitivity. Delta neglected.
