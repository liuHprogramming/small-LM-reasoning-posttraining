# Reasoning RL Report

This report is generated from saved run JSON files. It summarizes the main curriculum and RL findings for the CS336 reasoning post-training project.

## Headline Results

| Method | Seeds | General Accuracy | sum < 100 | Mean Absolute Error | Greedy@100 | Pass@8 |
|---|---:|---:|---:|---:|---:|---:|
| Old curriculum continuation | 3 | 80.7% +/- 0.4% | 64.8% +/- 1.0% | 8.56 +/- 0.23 | 77.0% | 81.0% |
| Targeted mixed-digit SFT | 3 | 87.7% +/- 1.3% | 85.4% +/- 0.8% | 1.29 +/- 0.06 | 81.0% | 99.0% |
| Unregularized RL polish | 1 | 90.2% | 85.6% | 0.98 | 89.0% | 96.0% |
| KL-regularized RL polish | 3 | 90.7% +/- 0.8% | 86.4% +/- 1.4% | 0.96 +/- 0.21 | 90.3% +/- 1.2% | 97.0% +/- 1.0% |
| KL-RL + copy penalty | 3 | 90.5% +/- 1.3% | 86.8% +/- 2.0% | 1.06 +/- 0.19 | 89.7% +/- 1.2% | 96.3% +/- 2.9% |

## Error Slices

| Method | sum < 100 | sum >= 100 | No Carry | With Carry |
|---|---:|---:|---:|---:|
| Old curriculum continuation | 64.8% +/- 1.0% | 96.4% +/- 1.4% | 81.2% +/- 1.5% | 79.7% +/- 2.5% |
| Targeted mixed-digit SFT | 85.4% +/- 0.8% | 90.1% +/- 3.5% | 90.0% +/- 1.6% | 84.7% +/- 3.4% |
| Unregularized RL polish | 85.6% | 94.6% | 93.4% | 85.6% |
| KL-regularized RL polish | 86.4% +/- 1.4% | 95.1% +/- 1.0% | 93.4% +/- 0.6% | 87.2% +/- 0.8% |
| KL-RL + copy penalty | 86.8% +/- 2.0% | 94.3% +/- 1.3% | 92.9% +/- 1.3% | 87.3% +/- 1.1% |

## Figures

- [general_accuracy.svg](figures/general_accuracy.svg)
- [error_slices.svg](figures/error_slices.svg)
- [sampling_tradeoff.svg](figures/sampling_tradeoff.svg)
- [kl_beta_sweep.svg](figures/kl_beta_sweep.svg)

## Qualitative Cases

- [failure_cases.md](failure_cases.md)

## KL-Beta Sweep

Single-seed 100-step KL-regularized RL runs from the targeted SFT checkpoint.

| KL Beta | General Accuracy | sum < 100 | Mean Absolute Error | Greedy@100 | Pass@8 | Parse Rate |
|---:|---:|---:|---:|---:|---:|---:|
| 0.02 | 91.4% | 87.7% | 0.80 | 88.0% | 98.0% | 100.0% |
| 0.05 | 91.6% | 87.7% | 0.77 | 89.0% | 98.0% | 100.0% |
| 0.10 | 91.6% | 87.7% | 0.81 | 89.0% | 100.0% | 100.0% |
