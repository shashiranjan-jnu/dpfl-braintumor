# Training time of the runs in manifest v2.6

| Grid | Group | Runs | Timed | Hours |
|---|---|---|---|---|
| week03_central | utility, central record and patient level | 25 | 25 | 4.5 |
| week04_unit_central | utility, central record and patient level | 10 | 10 | 2.2 |
| week04_unit_central_ext | utility, central record and patient level | 20 | 20 | 4.5 |
| week03_fed_seeds_a | utility, FedAvg partitions | 60 | 60 | 11.6 |
| week03_fed_seeds_b | utility, FedAvg partitions | 40 | 40 | 7.8 |
| week04_unit_fed | utility, FedAvg partitions | 10 | 10 | 2.5 |
| week04_udir_seeds | utility, FedAvg partitions | 15 | 15 | 2.8 |
| week03_local | local-only baselines | 18 | 18 | 0.9 |
| week05_client_count | H5 client count | 45 | 45 | 8.2 |
| week05_client_count_lr | H5 client count | 20 | 20 | 4.6 |
| week06_select_fedprox | FedProx and SCAFFOLD | 30 | 30 | 5.7 |
| week06_select_fedprox_ext | FedProx and SCAFFOLD | 30 | 30 | 5.7 |
| week06_scaffold_seeds_a | FedProx and SCAFFOLD | 45 | 45 | 8.4 |
| week06_scaffold_size | FedProx and SCAFFOLD | 75 | 75 | 14.2 |
| week07_wn_select | weight-noise comparator | 5 | 5 | 0.3 |
| week07_wn_seeds | weight-noise comparator | 10 | 10 | 0.4 |
| week07_lira_shadows | LiRA shadows | 64 | 64 | 7.2 |
| week07_wn_shadows | LiRA shadows | 32 | 32 | 0.9 |
| week03_select_fed | learning-rate selection (seed 0) | 40 | 40 | 8.1 |
| week04_select_udir | learning-rate selection (seed 0) | 6 | 6 | 1.1 |
| week04_select_unit | learning-rate selection (seed 0) | 8 | 8 | 2.0 |
| week14_slicecap | 7.4 slice cap and patient sampling, k_max 32 (seed 0 lr check and seeds 1 to 5) | 45 | 45 | 8.7 |
| week15_slicecap_lr | 7.4 slice cap and patient sampling, k_max 32 (seed 0 lr check and seeds 1 to 5) | 15 | 15 | 2.9 |
| week15_slicecap_lr_b | 7.4 slice cap and patient sampling, k_max 32 (seed 0 lr check and seeds 1 to 5) | 9 | 9 | 2.0 |
| week15_slicecap_lr_seeds | 7.4 slice cap and patient sampling, k_max 32 (seed 0 lr check and seeds 1 to 5) | 25 | 25 | 4.9 |
| week17_slicecap_lr_all | 7.4 slice cap and patient sampling, k_max 32 (seed 0 lr check and seeds 1 to 5) | 32 | 32 | 6.6 |
| week17_slicecap_lr_all_seeds | 7.4 slice cap and patient sampling, k_max 32 (seed 0 lr check and seeds 1 to 5) | 40 | 40 | 8.2 |
| week16_central_lr | central configurations at the selected learning rate (D75, D83) | 40 | 40 | 10.7 |
| week16_central_lr_seeds | central configurations at the selected learning rate (D75, D83) | 50 | 50 | 13.6 |
| week19_canary | 7.6 audits | 20 | 20 | 4.0 |
| week19_patient16_targets | 7.6 audits | 5 | 5 | 1.4 |
| week19_patient16_shadows | 7.6 audits | 16 | 16 | 3.0 |
| week19_m2_targets | 7.6 audits | 5 | 5 | 1.0 |
| week19_m2_shadows | 7.6 audits | 16 | 16 | 2.1 |
| week20_xai_dp | 7.7 explanations | 40 | 40 | 10.2 |
| week20_xai_es | 7.7 explanations | 3 | 3 | 0.4 |
| week20_xai_frac | 7.7 explanations | 18 | 18 | 0.6 |
| week26_gravpp_pilot | 9 Grav++ aggregation (seed 0 pilot and seeds 1 to 5, D116, D119) | 8 | 8 | 1.6 |
| week27_gravpp_seeds_a | 9 Grav++ aggregation (seed 0 pilot and seeds 1 to 5, D116, D119) | 45 | 45 | 10.5 |
| week27_gravpp_seeds_b | 9 Grav++ aggregation (seed 0 pilot and seeds 1 to 5, D116, D119) | 30 | 30 | 7.0 |

Runs listed 1070, unique runs timed 1021, missing 0. Total training time 193.1 GPU hours (sum of train_seconds; each run trained on one GPU).
