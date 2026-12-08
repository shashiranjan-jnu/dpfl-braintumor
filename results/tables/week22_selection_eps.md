# Privacy cost of learning-rate selection (D91)

One run (as stated), the four candidate runs composed, and the whole procedure (four selection runs and the released run). Stated epsilon with the run's accountant; per-patient epsilon (PLD) for the worst patient where defined. delta = 1e-5.

| Data | Configuration | Selected lr | eps, 1 run | eps, 4 runs | eps, 5 runs | per-patient, 1 run | per-patient, 4 runs | per-patient, 5 runs |
|---|---|---|---|---|---|---|---|---|
| full v1 data | record level, eps 8 | 0.01 | 7.96 | 18.39 | 21.20 |  |  |  |
| full v1 data | record level, eps 3 | 0.01 | 3.00 | 6.58 | 7.50 |  |  |  |
| full v1 data | record level, eps 1 | 0.003 | 1.00 | 2.13 | 2.41 |  |  |  |
| full v1 data | patient sampling, eps 64 | 0.01 | 63.69 | 169.63 | 202.12 | 59.22 | 160.72 | 191.27 |
| full v1 data | patient sampling, eps 32 | 0.01 | 31.90 | 80.71 | 94.84 | 29.57 | 76.24 | 89.90 |
| full v1 data | patient sampling, eps 16 | 0.01 | 15.96 | 38.56 | 44.95 | 14.80 | 36.26 | 42.33 |
| full v1 data | patient sampling, eps 8 | 0.003 | 7.96 | 18.39 | 21.20 | 7.37 | 17.19 | 19.85 |
| full v1 data | patient sampling, eps 3 | 0.003 | 3.00 | 6.58 | 7.50 | 2.76 | 6.10 | 6.96 |
| k_max 32 data | patient sampling, eps 16 | 0.01 | 15.96 | 38.56 | 44.95 | 14.80 | 36.26 | 42.33 |
| k_max 32 data | patient sampling, eps 32 | 0.01 | 31.90 | 80.71 | 94.84 | 29.57 | 76.24 | 89.90 |
| k_max 32 data | slice cap m 1, sigma 6.2604 | 0.01 | 2.23 | 4.84 | 5.50 | 32.00 | 88.39 | 105.19 |
| k_max 32 data | slice cap m 2, sigma 11.7333 | 0.003 | 1.11 | 2.36 | 2.68 | 32.00 | 88.37 | 105.16 |
| k_max 32 data | slice cap m 1, sigma 10.5125 | 0.003 | 1.25 | 2.68 | 3.03 | 16.00 | 40.91 | 48.04 |
| k_max 32 data | slice cap m 4, sigma 18.4543 | 0.003 | 0.67 | 1.43 | 1.62 | 32.00 | 88.30 | 105.06 |
| k_max 32 data | slice cap m 8, sigma 20.7770 | 0.001 | 0.59 | 1.26 | 1.42 | 32.00 | 88.23 | 104.97 |
| k_max 32 data | record level, sigma 20.8133 | 0.001 | 0.59 | 1.26 | 1.42 | 32.00 | 88.23 | 104.96 |
