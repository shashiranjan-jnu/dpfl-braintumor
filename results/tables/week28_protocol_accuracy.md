# Evaluation protocol and reported metric (D149)

| Arm | lr | Seeds | Accuracy, full (813) | Balanced accuracy, full | Accuracy, clean (747) | Balanced accuracy, clean | Accuracy, primary (602) | Balanced accuracy, primary |
|---|---|---|---|---|---|---|---|---|
| Central, no DP | 0.02 | 5 | 0.912 (0.897 to 0.928) | 0.919 (0.907 to 0.931) | 0.905 (0.888 to 0.921) | 0.908 (0.894 to 0.921) | 0.884 (0.865 to 0.902) | 0.881 (0.862 to 0.899) |
| Central, record-level DP, epsilon 8 | 0.01 | 5 | 0.833 (0.816 to 0.849) | 0.820 (0.798 to 0.841) | 0.819 (0.800 to 0.838) | 0.781 (0.754 to 0.809) | 0.778 (0.754 to 0.802) | 0.757 (0.730 to 0.783) |
| Central, patient-level DP, epsilon 32 | 0.01 | 5 | 0.817 (0.772 to 0.862) | 0.828 (0.783 to 0.872) | 0.801 (0.752 to 0.850) | 0.814 (0.767 to 0.861) | 0.777 (0.726 to 0.829) | 0.792 (0.748 to 0.836) |

Seed means with t-based 95% intervals, recomputed from stored predictions; full = test split before screening, clean = after the NCC check, primary = after the five-level screen and patient grouping.
