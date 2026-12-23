# Comparison metrics of PLAX-FL (D167)

| Arm | Test set | Images | Accuracy | Precision | Recall | F1 |
|---|---|---|---|---|---|---|
| Central, no DP | unscreened | 813 | 0.912 (0.897 to 0.928) | 0.910 (0.894 to 0.927) | 0.919 (0.907 to 0.931) | 0.913 (0.899 to 0.928) |
| Central, no DP | primary | 602 | 0.884 (0.865 to 0.902) | 0.877 (0.855 to 0.900) | 0.881 (0.862 to 0.899) | 0.876 (0.856 to 0.896) |
| FedAvg, no DP | unscreened | 813 | 0.884 (0.876 to 0.893) | 0.888 (0.879 to 0.896) | 0.875 (0.868 to 0.882) | 0.880 (0.872 to 0.887) |
| FedAvg, no DP | primary | 602 | 0.850 (0.836 to 0.864) | 0.845 (0.826 to 0.864) | 0.813 (0.805 to 0.822) | 0.825 (0.817 to 0.833) |
| FedAvg, record-level DP, epsilon 8 | unscreened | 813 | 0.829 (0.804 to 0.853) | 0.833 (0.810 to 0.856) | 0.808 (0.783 to 0.833) | 0.812 (0.784 to 0.841) |
| FedAvg, record-level DP, epsilon 8 | primary | 602 | 0.782 (0.747 to 0.818) | 0.760 (0.724 to 0.796) | 0.742 (0.712 to 0.772) | 0.741 (0.703 to 0.779) |
| FedAvg, 10 clients, no DP | unscreened | 813 | 0.883 (0.868 to 0.897) | 0.895 (0.883 to 0.906) | 0.878 (0.863 to 0.893) | 0.878 (0.862 to 0.893) |
| FedAvg, 10 clients, no DP | primary | 602 | 0.842 (0.822 to 0.861) | 0.841 (0.824 to 0.857) | 0.856 (0.836 to 0.876) | 0.837 (0.817 to 0.857) |
| FedAvg, 10 clients, record-level DP, epsilon 8 | unscreened | 813 | 0.747 (0.719 to 0.774) | 0.765 (0.725 to 0.805) | 0.718 (0.686 to 0.750) | 0.689 (0.634 to 0.744) |
| FedAvg, 10 clients, record-level DP, epsilon 8 | primary | 602 | 0.666 (0.624 to 0.709) | 0.671 (0.621 to 0.721) | 0.647 (0.610 to 0.685) | 0.601 (0.536 to 0.666) |
| Central, record-level DP, epsilon 8 | unscreened | 813 | 0.833 (0.816 to 0.849) | 0.840 (0.832 to 0.848) | 0.820 (0.798 to 0.841) | 0.819 (0.798 to 0.841) |
| Central, record-level DP, epsilon 8 | primary | 602 | 0.778 (0.754 to 0.802) | 0.762 (0.748 to 0.776) | 0.757 (0.730 to 0.783) | 0.747 (0.721 to 0.773) |
| Central, patient-level DP, epsilon 32 | unscreened | 813 | 0.817 (0.772 to 0.862) | 0.807 (0.760 to 0.855) | 0.828 (0.783 to 0.872) | 0.815 (0.768 to 0.862) |
| Central, patient-level DP, epsilon 32 | primary | 602 | 0.777 (0.726 to 0.829) | 0.749 (0.700 to 0.799) | 0.792 (0.748 to 0.836) | 0.763 (0.714 to 0.812) |

Means over seeds 1 to 5 with t-based 95% intervals. Precision, recall and F1 are macro averages, so recall equals balanced accuracy.
