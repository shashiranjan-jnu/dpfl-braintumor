Targets week19_m2_targets, shadows week19_m2_shadows (16 with logits). Image level: 2289 members, 602 primary non-members. Patient level: 107 member and 34 non-member persons with a Figshare image.

| Metric | n | Mean (95% CI) | Nominal | p vs nominal |
|---|---|---|---|---|
| image_auc | 5 | 0.4462 (0.4353 to 0.4572) | 0.5 | 0.000167 |
| image_tpr_at_fpr_0.01 | 5 | 0.0111 (0.0057 to 0.0165) | 0.01 | 0.602 |
| image_matched_auc | 5 | 0.4499 (0.4413 to 0.4585) | 0.5 | 8.4e-05 |
| image_matched_tpr_at_fpr_0.01 | 5 | 0.0116 (0.0032 to 0.0200) | 0.01 | 0.62 |
| image_figshare_auc | 5 | 0.4304 (0.4120 to 0.4489) | 0.5 | 0.000473 |
| image_figshare_tpr_at_fpr_0.01 | 5 | 0.0070 (0.0028 to 0.0112) | 0.01 | 0.121 |
| image_figshare_matched_auc | 5 | 0.4401 (0.4241 to 0.4562) | 0.5 | 0.000488 |
| image_figshare_matched_tpr_at_fpr_0.01 | 5 | 0.0097 (0.0037 to 0.0158) | 0.01 | 0.904 |
| patient_online_auc | 5 | 0.4273 (0.3934 to 0.4613) | 0.5 | 0.00402 |
| patient_online_tpr_at_fpr_0.1 | 5 | 0.0542 (0.0319 to 0.0765) | 0.1 | 0.00469 |
| patient_offline_auc | 5 | 0.5283 (0.4878 to 0.5688) | 0.5 | 0.124 |
| patient_offline_tpr_at_fpr_0.1 | 5 | 0.0935 (0.0751 to 0.1118) | 0.1 | 0.378 |
