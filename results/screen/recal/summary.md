| Level | Threshold (notebook 23) | Threshold (recalibrated) |
|---|---|---|
| L1 | 0.9252 | 0.9044 |
| L2 | 0.9318 | 0.9211 |
| L3 | 0.9649 | 0.9589 |
| L4 | 0.9745 | 0.9629 |

Hard negatives 11544, of which 495 share a stem and are removed.

| True level | Shortlist recall | Found (notebook 23) | Found (recalibrated) |
|---|---|---|---|
| L0 | 1.000 | 1.000 | 1.000 |
| L1 | 0.975 | 1.000 | 1.000 |
| L2 | 0.981 | 1.000 | 1.000 |
| L3 | 0.908 | 0.483 | 0.686 |
| L4 | 0.634 | 0.225 | 0.345 |

| Split | n | up to L0 | up to L1 | up to L2 | up to L3 | up to L4 | stem crosses splits | either |
|---|---|---|---|---|---|---|---|---|
| test | 813 | 0 | 62 | 105 | 111 | 118 | 141 | 234 |
| val | 422 | 0 | 26 | 45 | 50 | 51 | 100 | 145 |
| train | 2610 | 0 | 84 | 228 | 239 | 250 | 189 | 420 |
