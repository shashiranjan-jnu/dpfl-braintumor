| Level | Threshold (notebook 23) | Per pair, stems removed | Used |
|---|---|---|---|
| L1 | 0.9252 | 0.9044 | 0.9453 |
| L2 | 0.9318 | 0.9211 | 0.9572 |
| L3 | 0.9649 | 0.9589 | 0.9777 |
| L4 | 0.9745 | 0.9629 | 0.9803 |

Used = per-image false-match rate 0.001 on 3010 Figshare images (scripts/screen_null.py). Per-image rate of the per-pair thresholds: L1 0.0359, L2 0.0173, L3 0.0073, L4 0.0066. Per-image 1% thresholds: L1 0.9216, L2 0.9288, L3 0.9559, L4 0.9589.

Hard negatives 11544, of which 495 share a stem and are removed.

| True level | Shortlist recall | Found (notebook 23) | Found (recalibrated) |
|---|---|---|---|
| L0 | 1.000 | 1.000 | 1.000 |
| L1 | 0.975 | 1.000 | 1.000 |
| L2 | 0.981 | 1.000 | 1.000 |
| L3 | 0.908 | 0.483 | 0.311 |
| L4 | 0.634 | 0.225 | 0.115 |

| Split | n | up to L0 | up to L1 | up to L2 | up to L3 | up to L4 | stem crosses splits | either |
|---|---|---|---|---|---|---|---|---|
| test | 813 | 0 | 19 | 69 | 70 | 72 | 141 | 211 |
| val | 422 | 0 | 9 | 37 | 37 | 41 | 100 | 141 |
| train | 2610 | 0 | 26 | 173 | 174 | 185 | 189 | 372 |
