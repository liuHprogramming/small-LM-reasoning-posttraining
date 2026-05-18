# Multi-Seed Curriculum Report

Matched 500-step continuations from the same weighted 15/35/50 checkpoint.

## Mean +/- Std

| Method | Seeds | General Accuracy | sum < 100 Accuracy | Mean Absolute Error |
|---|---:|---:|---:|---:|
| old 15/35/50 mix | 3 | 80.7% +/- 0.4% | 64.8% +/- 1.0% | 8.56 +/- 0.23 |
| targeted mixed-digit mix | 3 | 87.7% +/- 1.3% | 85.4% +/- 0.8% | 1.29 +/- 0.06 |

## Per-Seed General Accuracy

| Seed | Old Mix | Targeted Mix | Gain |
|---:|---:|---:|---:|
| 0 | 80.8% | 87.4% | +6.6 |
| 1 | 81.0% | 89.2% | +8.2 |
| 2 | 80.2% | 86.6% | +6.4 |
