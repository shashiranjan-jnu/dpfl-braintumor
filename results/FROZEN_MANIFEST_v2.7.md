# Results freeze manifest

Built from commit f6428eaca9. Test set: primary, 602 images (no screened match up to L4 at per-image thresholds and no Figshare id stem crossing splits, D81, D82); v1 clean set (747) and clean_L4 (741) as sensitivities. Verify with `python scripts/freeze.py --check --version v2.7`.

| Group | Grid | Runs | Finished |
|---|---|---|---|
| utility, central record and patient level | week03_central | 25 | 25 |
| utility, central record and patient level | week04_unit_central | 10 | 10 |
| utility, central record and patient level | week04_unit_central_ext | 20 | 20 |
| utility, FedAvg partitions | week03_fed_seeds_a | 60 | 60 |
| utility, FedAvg partitions | week03_fed_seeds_b | 40 | 40 |
| utility, FedAvg partitions | week04_unit_fed | 10 | 10 |
| utility, FedAvg partitions | week04_udir_seeds | 15 | 15 |
| local-only baselines | week03_local | 18 | 18 |
| H5 client count | week05_client_count | 45 | 45 |
| H5 client count | week05_client_count_lr | 20 | 20 |
| FedProx and SCAFFOLD | week06_select_fedprox | 30 | 30 |
| FedProx and SCAFFOLD | week06_select_fedprox_ext | 30 | 30 |
| FedProx and SCAFFOLD | week06_scaffold_seeds_a | 45 | 45 |
| FedProx and SCAFFOLD | week06_scaffold_size | 75 | 75 |
| weight-noise comparator | week07_wn_select | 5 | 5 |
| weight-noise comparator | week07_wn_seeds | 10 | 10 |
| LiRA shadows | week07_lira_shadows | 64 | 64 |
| LiRA shadows | week07_wn_shadows | 32 | 32 |
| learning-rate selection (seed 0) | week03_select_fed | 40 | 40 |
| learning-rate selection (seed 0) | week04_select_udir | 6 | 6 |
| learning-rate selection (seed 0) | week04_select_unit | 8 | 8 |
| 7.4 slice cap and patient sampling, k_max 32 (seed 0 lr check and seeds 1 to 5) | week14_slicecap | 45 | 45 |
| 7.4 slice cap and patient sampling, k_max 32 (seed 0 lr check and seeds 1 to 5) | week15_slicecap_lr | 15 | 15 |
| 7.4 slice cap and patient sampling, k_max 32 (seed 0 lr check and seeds 1 to 5) | week15_slicecap_lr_b | 9 | 9 |
| 7.4 slice cap and patient sampling, k_max 32 (seed 0 lr check and seeds 1 to 5) | week15_slicecap_lr_seeds | 25 | 25 |
| 7.4 slice cap and patient sampling, k_max 32 (seed 0 lr check and seeds 1 to 5) | week17_slicecap_lr_all | 32 | 32 |
| 7.4 slice cap and patient sampling, k_max 32 (seed 0 lr check and seeds 1 to 5) | week17_slicecap_lr_all_seeds | 40 | 40 |
| central configurations at the selected learning rate (D75, D83) | week16_central_lr | 40 | 40 |
| central configurations at the selected learning rate (D75, D83) | week16_central_lr_seeds | 50 | 50 |
| 7.6 audits | week19_canary | 20 | 20 |
| 7.6 audits | week19_patient16_targets | 5 | 5 |
| 7.6 audits | week19_patient16_shadows | 16 | 16 |
| 7.6 audits | week19_m2_targets | 5 | 5 |
| 7.6 audits | week19_m2_shadows | 16 | 16 |
| 7.7 explanations | week20_xai_dp | 40 | 40 |
| 7.7 explanations | week20_xai_es | 3 | 3 |
| 7.7 explanations | week20_xai_frac | 18 | 18 |
| 9 Grav++ aggregation (seed 0 pilot and seeds 1 to 5, D116, D119) | week26_gravpp_pilot | 8 | 8 |
| 9 Grav++ aggregation (seed 0 pilot and seeds 1 to 5, D116, D119) | week27_gravpp_seeds_a | 45 | 45 |
| 9 Grav++ aggregation (seed 0 pilot and seeds 1 to 5, D116, D119) | week27_gravpp_seeds_b | 30 | 30 |

Total 1070 runs, 1070 finished. 307 files hashed (tables, figures, figure data, NCC results, probe baselines, split and duplicate manifests).
