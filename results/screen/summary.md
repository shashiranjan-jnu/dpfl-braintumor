## Thresholds (hard different-patient Figshare pairs, false-match rate 0.001)

| Level | Threshold | Negatives | At or above | Max | Median |
|---|---|---|---|---|---|
| L1 | 0.9252 | 11544 | 12 | 0.9521 | 0.6384 |
| L2 | 0.9318 | 11544 | 12 | 0.9521 | 0.6573 |
| L3 | 0.9649 | 11544 | 12 | 0.9845 | 0.8124 |
| L4 | 0.9744 | 11544 | 12 | 0.9845 | 0.8372 |

## Recall on synthetic copies (1000 per level)

| True level | Shortlist recall | Found by L0 | L1 | L2 | L3 | L4 |
|---|---|---|---|---|---|---|
| L0 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| L1 | 0.975 | 0.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| L2 | 0.981 | 0.000 | 0.009 | 1.000 | 1.000 | 1.000 |
| L3 | 0.908 | 0.000 | 0.000 | 0.000 | 0.363 | 0.483 |
| L4 | 0.634 | 0.000 | 0.001 | 0.002 | 0.150 | 0.225 |

## Confusion (rows true level, columns lowest matching level)

| True | L0 | L1 | L2 | L3 | L4 | none |
|---|---|---|---|---|---|---|
| L0 | 1000 | 0 | 0 | 0 | 0 | 0 |
| L1 | 0 | 1000 | 0 | 0 | 0 | 0 |
| L2 | 0 | 9 | 991 | 0 | 0 | 0 |
| L3 | 0 | 0 | 0 | 363 | 120 | 517 |
| L4 | 0 | 1 | 1 | 148 | 75 | 775 |

## Contamination against other splits

| Split | n | up to L0 | up to L1 | up to L2 | up to L3 | up to L4 |
|---|---|---|---|---|---|---|
| test | 813 | 0 | 30 | 83 | 86 | 88 |
| val | 422 | 0 | 15 | 37 | 41 | 42 |
| train | 2610 | 0 | 41 | 196 | 202 | 209 |

Agreement with v1 (test): {"v1_flagged": 66, "v1_flagged_found_up_to_L2": 66, "v1_flagged_found_up_to_L4": 66, "new_up_to_L4_not_in_v1": 22}

Runtime (s): {"features": 463.8, "shortlist": 1.6, "L0": 0.4, "L1": 2.1, "L2": 8.1, "L3": 3389.8, "L4": 3374.7}
