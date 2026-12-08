# Earlier analyses on the primary test set (D95)

Primary test set 602 images, clean set 747. 315 runs re-scored; every clean-set balanced accuracy reproduced exactly before the primary value was written.

## Balanced accuracy per configuration (seeds 1 to 5)

| Mode | Algorithm | Scenario | Local client | Regime | lr | n | Clean | Primary (95% CI) | Change |
|---|---|---|---|---|---|---|---|---|---|
| federated | fedavg | dir0.5_k10 |  | eps 8 | 0.01 | 5 | 0.624 | 0.611 (0.557 to 0.665) | -0.013 |
| federated | fedavg | natural3 |  | weight noise 0.5 | 0.01 | 5 | 0.254 | 0.255 (0.243 to 0.266) | +0.000 |
| federated | fedavg | dir0.5_k5 |  | eps 8 | 0.01 | 5 | 0.731 | 0.708 (0.642 to 0.775) | -0.023 |
| federated | fedavg | dir0.5_k10 |  | eps 3 | 0.003 | 5 | 0.590 | 0.578 (0.537 to 0.618) | -0.012 |
| central | fedavg | natural3 |  | patient eps 64 | 0.02 | 5 | 0.820 | 0.794 (0.760 to 0.828) | -0.026 |
| federated | fedavg | dir0.5_k5 |  | eps 3 | 0.003 | 5 | 0.669 | 0.652 (0.621 to 0.683) | -0.016 |
| federated | scaffold | dir0.1_k10 |  | no DP | 0.01 | 5 | 0.790 | 0.776 (0.757 to 0.795) | -0.014 |
| federated | scaffold | dir0.1_k10 |  | eps 3 | 0.003 | 5 | 0.592 | 0.577 (0.516 to 0.639) | -0.014 |
| federated | fedavg | dir0.5_k15 |  | no DP | 0.01 | 5 | 0.886 | 0.861 (0.848 to 0.875) | -0.025 |
| central | fedavg | natural3 |  | patient eps 3 | 0.02 | 5 | 0.251 | 0.251 (0.249 to 0.252) | -0.000 |
| federated | fedavg | dir0.1_k10 |  | eps 1 | 0.003 | 5 | 0.317 | 0.312 (0.291 to 0.333) | -0.005 |
| federated | fedavg | dir0.5_k5 |  | eps 8 | 0.003 | 5 | 0.694 | 0.672 (0.649 to 0.696) | -0.021 |
| federated | fedavg | dir0.5_k3 |  | eps 3 | 0.003 | 5 | 0.677 | 0.652 (0.613 to 0.691) | -0.025 |
| federated | scaffold | natural3 |  | no DP | 0.01 | 5 | 0.879 | 0.849 (0.834 to 0.864) | -0.030 |
| federated | fedavg | dir0.5_k15 |  | eps 8 | 0.003 | 5 | 0.655 | 0.637 (0.563 to 0.711) | -0.019 |
| federated | fedavg | dir5.0_k10 |  | no DP | 0.01 | 5 | 0.884 | 0.859 (0.835 to 0.884) | -0.024 |
| federated | scaffold | dir0.5_k10 |  | no DP | 0.01 | 5 | 0.877 | 0.857 (0.838 to 0.876) | -0.020 |
| federated | fedavg | natural3 |  | patient eps 8 | 0.003 | 5 | 0.398 | 0.387 (0.317 to 0.457) | -0.011 |
| central | fedavg | natural3 |  | patient eps 8 | 0.02 | 5 | 0.337 | 0.338 (0.280 to 0.396) | +0.001 |
| central | fedavg | natural3 |  | clip only | 0.02 | 5 | 0.845 | 0.817 (0.786 to 0.848) | -0.028 |
| central | fedavg | natural3 |  | eps 3 | 0.02 | 5 | 0.648 | 0.627 (0.554 to 0.701) | -0.020 |
| federated | fedavg | dir0.1_k10 |  | eps 3 | 0.003 | 5 | 0.589 | 0.578 (0.535 to 0.620) | -0.012 |
| federated | fedavg | dir0.5_k15 |  | eps 3 | 0.003 | 5 | 0.525 | 0.515 (0.438 to 0.591) | -0.010 |
| federated | scaffold | dir5.0_k10 |  | eps 3 | 0.003 | 5 | 0.585 | 0.573 (0.525 to 0.620) | -0.013 |
| federated | fedavg | natural3 |  | eps 3 | 0.003 | 5 | 0.674 | 0.656 (0.645 to 0.666) | -0.018 |
| central | fedavg | natural3 |  | patient eps 16 | 0.02 | 5 | 0.565 | 0.558 (0.527 to 0.588) | -0.008 |
| central | fedavg | natural3 |  | patient eps 32 | 0.02 | 5 | 0.727 | 0.709 (0.663 to 0.755) | -0.018 |
| federated | fedavg | iid_k10 |  | eps 8 | 0.003 | 5 | 0.673 | 0.653 (0.628 to 0.678) | -0.019 |
| central | fedavg | natural3 |  | patient clip only | 0.02 | 5 | 0.872 | 0.843 (0.827 to 0.860) | -0.028 |
| federated | fedavg | dir0.5_k5 |  | no DP | 0.01 | 5 | 0.892 | 0.867 (0.856 to 0.878) | -0.024 |
| federated | fedavg | dir0.1_k10 |  | eps 8 | 0.003 | 5 | 0.635 | 0.614 (0.574 to 0.654) | -0.021 |
| federated | scaffold | dir5.0_k10 |  | eps 8 | 0.003 | 5 | 0.669 | 0.648 (0.620 to 0.677) | -0.020 |
| federated | fedavg | dir0.5_k10 |  | eps 8 | 0.003 | 5 | 0.669 | 0.647 (0.610 to 0.685) | -0.022 |
| federated | fedavg | dir0.1_k10 |  | no DP | 0.01 | 5 | 0.817 | 0.800 (0.788 to 0.811) | -0.017 |
| federated | scaffold | natural3 |  | eps 3 | 0.003 | 5 | 0.671 | 0.653 (0.647 to 0.659) | -0.018 |
| federated | scaffold | natural3 |  | eps 8 | 0.01 | 5 | 0.790 | 0.769 (0.738 to 0.800) | -0.021 |
| federated | fedavg | dir5.0_k10 |  | eps 8 | 0.003 | 5 | 0.674 | 0.653 (0.623 to 0.684) | -0.020 |
| federated | scaffold | dir0.5_k10 |  | eps 3 | 0.003 | 5 | 0.582 | 0.570 (0.526 to 0.614) | -0.012 |
| federated | fedavg | iid_k10 |  | no DP | 0.01 | 5 | 0.891 | 0.866 (0.854 to 0.878) | -0.025 |
| federated | fedavg | dir0.5_k3 |  | no DP | 0.01 | 5 | 0.853 | 0.840 (0.815 to 0.864) | -0.013 |
| federated | fedavg | iid_k10 |  | eps 1 | 0.003 | 5 | 0.344 | 0.341 (0.308 to 0.373) | -0.003 |
| federated | scaffold | dir5.0_k10 |  | no DP | 0.01 | 5 | 0.892 | 0.863 (0.850 to 0.876) | -0.029 |
| federated | fedavg | dir0.5_k3 |  | eps 8 | 0.01 | 5 | 0.779 | 0.754 (0.715 to 0.794) | -0.025 |
| central | fedavg | natural3 |  | no DP | 0.02 | 5 | 0.908 | 0.881 (0.862 to 0.899) | -0.027 |
| federated | fedavg | natural3 |  | eps 8 | 0.01 | 5 | 0.765 | 0.742 (0.712 to 0.772) | -0.023 |
| federated | fedavg | natural3 |  | weight noise 0.003 | 0.01 | 5 | 0.801 | 0.780 (0.762 to 0.797) | -0.021 |
| federated | scaffold | iid_k10 |  | eps 3 | 0.003 | 5 | 0.589 | 0.578 (0.549 to 0.607) | -0.011 |
| federated | fedavg | dir5.0_k10 |  | eps 1 | 0.003 | 5 | 0.328 | 0.326 (0.280 to 0.373) | -0.002 |
| federated | scaffold | dir0.1_k10 |  | eps 8 | 0.003 | 5 | 0.661 | 0.641 (0.613 to 0.669) | -0.020 |
| federated | fedavg | natural3 |  | eps 1 | 0.003 | 5 | 0.525 | 0.513 (0.459 to 0.568) | -0.012 |
| central | fedavg | natural3 |  | eps 8 | 0.02 | 5 | 0.778 | 0.758 (0.725 to 0.791) | -0.021 |
| federated | fedavg | dir0.5_k10 |  | eps 1 | 0.003 | 5 | 0.331 | 0.329 (0.283 to 0.374) | -0.003 |
| federated | fedavg | dir5.0_k10 |  | eps 3 | 0.003 | 5 | 0.583 | 0.572 (0.530 to 0.613) | -0.012 |
| federated | fedavg | dir0.5_k15 |  | eps 8 | 0.01 | 5 | 0.525 | 0.515 (0.440 to 0.589) | -0.010 |
| federated | scaffold | dir0.5_k10 |  | eps 8 | 0.003 | 5 | 0.666 | 0.645 (0.609 to 0.680) | -0.021 |
| federated | scaffold | iid_k10 |  | no DP | 0.01 | 5 | 0.896 | 0.869 (0.851 to 0.887) | -0.027 |
| federated | fedavg | iid_k10 |  | eps 3 | 0.003 | 5 | 0.593 | 0.581 (0.550 to 0.612) | -0.011 |
| federated | fedavg | udir0.5_k10 |  | patient eps 8 | 0.01 | 5 | 0.271 | 0.274 (0.234 to 0.315) | +0.003 |
| federated | fedavg | dir0.5_k10 |  | no DP | 0.01 | 5 | 0.870 | 0.856 (0.836 to 0.876) | -0.014 |
| central | fedavg | natural3 |  | eps 1 | 0.02 | 5 | 0.326 | 0.324 (0.264 to 0.384) | -0.002 |
| federated | fedavg | dir0.5_k3 |  | eps 8 | 0.003 | 5 | 0.675 | 0.654 (0.583 to 0.726) | -0.021 |
| federated | scaffold | iid_k10 |  | eps 8 | 0.003 | 5 | 0.671 | 0.652 (0.629 to 0.675) | -0.019 |
| federated | fedavg | natural3 |  | no DP | 0.01 | 5 | 0.841 | 0.813 (0.805 to 0.822) | -0.028 |

## Sensitivity per class

| Source | Regime | n | Glioma | Meningioma | No tumour | Pituitary | Missed | Bal. acc. |
|---|---|---|---|---|---|---|---|---|
| v1 (lr as in the earlier study) | Central, patient, eps 64 | 5 | 0.690 | 0.709 | 0.868 | 0.911 | 0.042 | 0.794 |
| v1 (lr as in the earlier study) | Central, patient, eps 3 | 5 | 0.000 | 0.009 | 0.982 | 0.012 | 0.984 | 0.251 |
| v1 (lr as in the earlier study) | FedAvg natural, patient, eps 8 | 5 | 0.752 | 0.264 | 0.100 | 0.432 | 0.035 | 0.387 |
| v1 (lr as in the earlier study) | Central, patient, eps 8 | 5 | 0.264 | 0.147 | 0.825 | 0.116 | 0.537 | 0.338 |
| v1 (lr as in the earlier study) | Central, clip only | 5 | 0.777 | 0.711 | 0.793 | 0.986 | 0.031 | 0.817 |
| v1 (lr as in the earlier study) | Central, eps 3 | 5 | 0.858 | 0.179 | 0.568 | 0.905 | 0.051 | 0.627 |
| v1 (lr as in the earlier study) | FedAvg natural, eps 3 | 5 | 0.872 | 0.183 | 0.579 | 0.990 | 0.029 | 0.656 |
| v1 (lr as in the earlier study) | Central, patient, eps 16 | 5 | 0.539 | 0.365 | 0.821 | 0.506 | 0.160 | 0.558 |
| v1 (lr as in the earlier study) | Central, patient, eps 32 | 5 | 0.687 | 0.466 | 0.843 | 0.839 | 0.045 | 0.709 |
| v1 (lr as in the earlier study) | Central, patient, clip only | 5 | 0.743 | 0.771 | 0.904 | 0.956 | 0.033 | 0.843 |
| v1 (lr as in the earlier study) | Central, no DP | 5 | 0.776 | 0.860 | 0.911 | 0.976 | 0.019 | 0.881 |
| v1 (lr as in the earlier study) | FedAvg natural, eps 8 | 5 | 0.820 | 0.590 | 0.575 | 0.984 | 0.030 | 0.742 |
| v1 (lr as in the earlier study) | FedAvg, weight noise s=0.003 | 5 | 0.803 | 0.803 | 0.536 | 0.977 | 0.014 | 0.780 |
| v1 (lr as in the earlier study) | FedAvg natural, eps 1 | 5 | 0.832 | 0.154 | 0.314 | 0.753 | 0.040 | 0.513 |
| v1 (lr as in the earlier study) | Central, eps 8 | 5 | 0.841 | 0.522 | 0.689 | 0.979 | 0.031 | 0.758 |
| v1 (lr as in the earlier study) | Central, eps 1 | 5 | 0.828 | 0.086 | 0.118 | 0.263 | 0.038 | 0.324 |
| v1 (lr as in the earlier study) | FedAvg natural, no DP | 5 | 0.796 | 0.801 | 0.675 | 0.981 | 0.013 | 0.813 |
| tuned central (selected lr) | Central, patient sampling, clip only | 5 | 0.743 | 0.771 | 0.904 | 0.956 | 0.033 | 0.843 |
| tuned central (selected lr) | Central, record level, clip only | 5 | 0.805 | 0.624 | 0.721 | 0.984 | 0.031 | 0.783 |
| tuned central (selected lr) | Central, record level, eps 1 | 5 | 0.865 | 0.117 | 0.514 | 0.988 | 0.038 | 0.621 |
| tuned central (selected lr) | Central, patient sampling, eps 16 | 5 | 0.652 | 0.602 | 0.889 | 0.831 | 0.068 | 0.743 |
| tuned central (selected lr) | Central, patient sampling, eps 3 | 5 | 0.265 | 0.386 | 0.900 | 0.341 | 0.322 | 0.473 |
| tuned central (selected lr) | Central, record level, eps 3 | 5 | 0.828 | 0.412 | 0.689 | 0.981 | 0.036 | 0.727 |
| tuned central (selected lr) | Central, patient sampling, eps 32 | 5 | 0.713 | 0.658 | 0.896 | 0.900 | 0.057 | 0.792 |
| tuned central (selected lr) | Central, patient sampling, eps 64 | 5 | 0.727 | 0.693 | 0.886 | 0.911 | 0.044 | 0.804 |
| tuned central (selected lr) | Central, patient sampling, eps 8 | 5 | 0.518 | 0.573 | 0.904 | 0.596 | 0.148 | 0.648 |
| tuned central (selected lr) | Central, record level, eps 8 | 5 | 0.821 | 0.544 | 0.679 | 0.984 | 0.033 | 0.757 |

## Client count (Dirichlet alpha 0.5, slope on ln K over 20 runs)

| Regime | lr | Clean slope (p) | Primary slope (p) | Primary K 3 | Primary K 15 |
|---|---|---|---|---|---|
| eps 3 | 0.003 | -0.096 (3.97e-06) | -0.088 (2.29e-05) | 0.652 | 0.515 |
| eps 8 | 0.003 | -0.016 (0.38) | -0.014 (0.377) | 0.654 | 0.637 |
| eps 8 | 0.01 | -0.156 (7.68e-08) | -0.146 (1.45e-07) | 0.754 | 0.515 |
| no DP | 0.01 | +0.013 (0.0789) | +0.009 (0.136) | 0.840 | 0.861 |

## SCAFFOLD (size-weighted) against FedAvg, paired over seeds, Holm over configurations

| Configuration | lr | Full diff (p Holm) | Primary FedAvg | Primary SCAFFOLD | Primary diff (p Holm) |
|---|---|---|---|---|---|
| dir0.1_k10 | eps 3 | 0.003 | +0.0008 (1.000) | 0.578 | 0.577 | -0.0004 (1.000) |
| dir0.1_k10 | eps 8 | 0.003 | +0.0283 (1.000) | 0.614 | 0.641 | +0.0266 (0.483) |
| dir0.1_k10 | no DP | 0.01 | -0.0282 (0.172) | 0.800 | 0.776 | -0.0238 (0.236) |
| dir0.5_k10 | eps 3 | 0.003 | -0.0058 (1.000) | 0.578 | 0.570 | -0.0079 (1.000) |
| dir0.5_k10 | eps 8 | 0.003 | -0.0053 (1.000) | 0.647 | 0.645 | -0.0027 (1.000) |
| dir0.5_k10 | no DP | 0.01 | +0.0107 (0.566) | 0.856 | 0.857 | +0.0010 (1.000) |
| dir5.0_k10 | eps 3 | 0.003 | +0.0013 (1.000) | 0.572 | 0.573 | +0.0010 (1.000) |
| dir5.0_k10 | eps 8 | 0.003 | -0.0042 (0.075) | 0.653 | 0.648 | -0.0050 (0.148) |
| dir5.0_k10 | no DP | 0.01 | +0.0083 (1.000) | 0.859 | 0.863 | +0.0038 (1.000) |
| iid_k10 | eps 3 | 0.003 | -0.0025 (1.000) | 0.581 | 0.578 | -0.0031 (1.000) |
| iid_k10 | eps 8 | 0.003 | -0.0009 (1.000) | 0.653 | 0.652 | -0.0011 (1.000) |
| iid_k10 | no DP | 0.01 | +0.0051 (1.000) | 0.866 | 0.869 | +0.0028 (1.000) |
| natural3 | eps 3 | 0.003 | -0.0010 (1.000) | 0.656 | 0.653 | -0.0029 (1.000) |
| natural3 | eps 8 | 0.01 | +0.0169 (0.172) | 0.742 | 0.769 | +0.0267 (0.624) |
| natural3 | no DP | 0.01 | +0.0247 (0.064) | 0.813 | 0.849 | +0.0354 (0.007) |

## Earlier explanation analysis on primary images (correctly classified Figshare test images)

| Mode | Scenario | Regime | n | Pointing | IoU 15% | Mass in mask | Mask area | Consistency | Bal. acc. |
|---|---|---|---|---|---|---|---|---|---|
| central | natural3 | no DP | 5 | 0.171 | 0.075 | 0.0285 | 0.0159 | 0.689 | 0.881 |
| central | natural3 | clip only | 5 | 0.154 | 0.073 | 0.0270 | 0.0152 | 0.642 | 0.817 |
| central | natural3 | eps 8 | 5 | 0.128 | 0.062 | 0.0246 | 0.0146 | 0.454 | 0.758 |
| central | natural3 | eps 3 | 5 | 0.090 | 0.041 | 0.0216 | 0.0140 | 0.278 | 0.627 |
| central | natural3 | eps 1 | 5 | 0.083 | 0.028 | 0.0236 | 0.0179 | 0.236 | 0.324 |
| central | natural3 | patient eps 8 | 5 | 0.086 | 0.030 | 0.0249 | 0.0193 | 0.212 | 0.338 |
| central | natural3 | patient eps 3 | 5 | 0.056 | 0.023 | 0.0177 | 0.0142 | 0.237 | 0.251 |
| central | natural3 | patient clip only | 5 | 0.175 | 0.075 | 0.0282 | 0.0158 | 0.610 | 0.843 |
| central | natural3 | patient eps 16 | 5 | 0.064 | 0.028 | 0.0216 | 0.0157 | 0.222 | 0.558 |
| central | natural3 | patient eps 32 | 5 | 0.081 | 0.035 | 0.0226 | 0.0151 | 0.292 | 0.709 |
| central | natural3 | patient eps 64 | 5 | 0.107 | 0.048 | 0.0252 | 0.0157 | 0.364 | 0.794 |
| federated | dir0.1_k10 | eps 1 | 3 | 0.041 | 0.028 | 0.0196 | 0.0187 | 0.285 | 0.306 |
| federated | dir0.1_k10 | eps 3 | 3 | 0.069 | 0.039 | 0.0218 | 0.0142 | 0.350 | 0.559 |
| federated | dir0.1_k10 | eps 8 | 3 | 0.117 | 0.058 | 0.0233 | 0.0140 | 0.474 | 0.607 |
| federated | dir0.1_k10 | no DP | 3 | 0.161 | 0.070 | 0.0261 | 0.0149 | 0.689 | 0.797 |
| federated | dir0.5_k10 | eps 1 | 3 | 0.045 | 0.018 | 0.0204 | 0.0194 | 0.306 | 0.331 |
| federated | dir0.5_k10 | eps 3 | 3 | 0.093 | 0.048 | 0.0219 | 0.0137 | 0.428 | 0.579 |
| federated | dir0.5_k10 | eps 8 | 3 | 0.085 | 0.058 | 0.0234 | 0.0137 | 0.492 | 0.654 |
| federated | dir0.5_k10 | no DP | 3 | 0.156 | 0.073 | 0.0269 | 0.0150 | 0.715 | 0.850 |
| federated | dir5.0_k10 | eps 1 | 3 | 0.050 | 0.023 | 0.0222 | 0.0188 | 0.314 | 0.328 |
| federated | dir5.0_k10 | eps 3 | 3 | 0.090 | 0.047 | 0.0218 | 0.0136 | 0.437 | 0.569 |
| federated | dir5.0_k10 | eps 8 | 3 | 0.082 | 0.058 | 0.0233 | 0.0136 | 0.507 | 0.666 |
| federated | dir5.0_k10 | no DP | 3 | 0.176 | 0.074 | 0.0277 | 0.0155 | 0.698 | 0.861 |
| federated | iid_k10 | eps 1 | 3 | 0.047 | 0.017 | 0.0199 | 0.0193 | 0.304 | 0.328 |
| federated | iid_k10 | eps 3 | 3 | 0.082 | 0.052 | 0.0227 | 0.0135 | 0.457 | 0.584 |
| federated | iid_k10 | eps 8 | 3 | 0.084 | 0.059 | 0.0234 | 0.0136 | 0.509 | 0.661 |
| federated | iid_k10 | no DP | 3 | 0.150 | 0.074 | 0.0277 | 0.0156 | 0.697 | 0.861 |
| federated | natural3 | eps 1 | 3 | 0.047 | 0.028 | 0.0195 | 0.0146 | 0.348 | 0.521 |
| federated | natural3 | eps 3 | 3 | 0.077 | 0.055 | 0.0229 | 0.0136 | 0.503 | 0.658 |
| federated | natural3 | eps 8 | 3 | 0.094 | 0.050 | 0.0240 | 0.0150 | 0.459 | 0.755 |
| federated | natural3 | no DP | 3 | 0.163 | 0.074 | 0.0277 | 0.0156 | 0.662 | 0.812 |

| Level | Metric | Points | r with accuracy | p | b sigma | p sigma |
|---|---|---|---|---|---|---|
| model | Grad-CAM top-15% IoU | 111 | 0.831 | 1.50e-29 | -0.0004 | 0.334 |
| model | Cross-seed consistency IoU | 115 | 0.789 | 1.13e-25 | 0.0049 | 0.158 |
| configuration | Grad-CAM top-15% IoU | 31 | 0.904 | 3.43e-12 | -0.0006 | 0.313 |
| configuration | Cross-seed consistency IoU | 31 | 0.829 | 8.39e-09 | 0.0056 | 0.381 |
