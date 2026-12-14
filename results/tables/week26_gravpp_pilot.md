# Grav++ pilot against FedAvg, seed 0 (D116)

Seed 0 is the learning-rate selection seed; this table decides whether the full Grav++ grid is run, it is not a reported result.

| scenario   | epsilon   |     lr | algorithm   | status   |   best_val_loss |   best_round |   bal_acc_clean |   bal_acc_primary |   grav_w_min |   grav_w_max |   grav_rep_min |   grav_rep_max |
|:-----------|:----------|-------:|:------------|:---------|----------------:|-------------:|----------------:|------------------:|-------------:|-------------:|---------------:|---------------:|
| natural3   | no DP     | 0.0030 | Grav++      | ok       |          0.6835 |           67 |          0.8060 |            0.7883 |       0.1219 |       0.6357 |         0.0403 |         0.0740 |
| natural3   | no DP     | 0.0030 | FedAvg      | ok       |          0.4469 |           61 |          0.7749 |            0.7444 |     nan      |     nan      |       nan      |       nan      |
| natural3   | no DP     | 0.0100 | Grav++      | ok       |          0.4393 |           58 |          0.8670 |            0.8291 |       0.0236 |       0.9139 |         0.0306 |         0.0795 |
| natural3   | no DP     | 0.0100 | FedAvg      | ok       |          0.3333 |           29 |          0.7998 |            0.7774 |     nan      |     nan      |       nan      |       nan      |
| dir0.5_k10 | no DP     | 0.0030 | Grav++      | ok       |          0.4056 |           23 |          0.8114 |            0.7937 |       0.0245 |       0.2798 |         0.0365 |         0.0736 |
| dir0.5_k10 | no DP     | 0.0030 | FedAvg      | ok       |          0.3559 |           89 |          0.8134 |            0.7997 |     nan      |     nan      |       nan      |       nan      |
| dir0.5_k10 | no DP     | 0.0100 | Grav++      | ok       |          0.3205 |           33 |          0.8598 |            0.8430 |       0.0003 |       0.3971 |         0.0121 |         0.1990 |
| dir0.5_k10 | no DP     | 0.0100 | FedAvg      | ok       |          0.3182 |           87 |          0.8746 |            0.8596 |     nan      |     nan      |       nan      |       nan      |
| natural3   | 8.0       | 0.0030 | Grav++      | ok       |          1.3244 |           22 |          0.3882 |            0.3821 |       0.0870 |       0.5689 |         0.1447 |         0.6079 |
| natural3   | 8.0       | 0.0030 | FedAvg      | ok       |          0.7798 |           74 |          0.6837 |            0.6664 |     nan      |     nan      |       nan      |       nan      |
| natural3   | 8.0       | 0.0100 | Grav++      | ok       |          2.1495 |            3 |          0.3071 |            0.3167 |       0.0232 |       0.8761 |         0.1632 |         0.6079 |
| natural3   | 8.0       | 0.0100 | FedAvg      | ok       |          0.6565 |           49 |          0.7720 |            0.7438 |     nan      |     nan      |       nan      |       nan      |
| dir0.5_k10 | 8.0       | 0.0030 | Grav++      | ok       |          0.9687 |           10 |          0.5936 |            0.5845 |       0.0027 |       0.3327 |         0.2248 |         0.2781 |
| dir0.5_k10 | 8.0       | 0.0030 | FedAvg      | ok       |          0.7633 |           85 |          0.6787 |            0.6679 |     nan      |     nan      |       nan      |       nan      |
| dir0.5_k10 | 8.0       | 0.0100 | Grav++      | ok       |          1.1459 |            3 |          0.5030 |            0.4880 |       0.0021 |       0.3661 |         0.2248 |         0.2781 |
| dir0.5_k10 | 8.0       | 0.0100 | FedAvg      | ok       |          0.8772 |           14 |          0.5695 |            0.5569 |     nan      |     nan      |       nan      |       nan      |
