Targets week19_patient16_targets, shadows week19_patient16_shadows (16 with logits). Image level: 2610 members, 602 primary non-members. Patient level: 107 member and 34 non-member persons with a Figshare image.

| Metric | n | Mean (95% CI) | Nominal | p vs nominal |
|---|---|---|---|---|
| image_auc | 5 | 0.5209 (0.5081 to 0.5338) | 0.5 | 0.0106 |
| image_tpr_at_fpr_0.01 | 5 | 0.0182 (0.0128 to 0.0237) | 0.01 | 0.0139 |
| image_matched_auc | 5 | 0.5253 (0.4994 to 0.5512) | 0.5 | 0.0532 |
| image_matched_tpr_at_fpr_0.01 | 5 | 0.0180 (0.0127 to 0.0233) | 0.01 | 0.0138 |
| image_figshare_auc | 5 | 0.5228 (0.5119 to 0.5337) | 0.5 | 0.00438 |
| image_figshare_tpr_at_fpr_0.01 | 5 | 0.0113 (-0.0020 to 0.0247) | 0.01 | 0.795 |
| image_figshare_matched_auc | 5 | 0.5205 (0.5058 to 0.5351) | 0.5 | 0.0179 |
| image_figshare_matched_tpr_at_fpr_0.01 | 5 | 0.0114 (-0.0003 to 0.0232) | 0.01 | 0.751 |
| patient_online_auc | 5 | 0.4915 (0.4477 to 0.5354) | 0.5 | 0.62 |
| patient_online_tpr_at_fpr_0.1 | 5 | 0.1589 (0.0815 to 0.2363) | 0.1 | 0.102 |
| patient_offline_auc | 5 | 0.5115 (0.4720 to 0.5511) | 0.5 | 0.464 |
| patient_offline_tpr_at_fpr_0.1 | 5 | 0.1065 (0.0406 to 0.1725) | 0.1 | 0.797 |
