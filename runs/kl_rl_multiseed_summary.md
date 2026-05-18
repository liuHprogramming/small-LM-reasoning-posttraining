# KL-Regularized RL Multi-Seed Summary

KL-regularized RL was run for 100 steps from the targeted mixed-digit SFT
checkpoint. The targeted SFT checkpoint was also used as the frozen KL
reference with `kl_beta=0.05`.

| Seed | Run Directory | General Accuracy | sum < 100 | Mean Absolute Error | Greedy@100 | Pass@8 | Parse Rate |
|---:|---|---:|---:|---:|---:|---:|---:|
| 0 | `runs/rl_targeted_kl_polish_100_b005` | 91.6% | 87.7% | 0.77 | 89.0% | 98.0% | 100.0% |
| 1 | `runs/rl_targeted_kl_polish_100_b005_seed1` | 90.4% | 84.9% | 1.18 | 91.0% | 97.0% | 100.0% |
| 2 | `runs/rl_targeted_kl_polish_100_b005_seed2` | 90.2% | 86.5% | 0.92 | 91.0% | 96.0% | 100.0% |
| mean +/- std | - | 90.7% +/- 0.8% | 86.4% +/- 1.4% | 0.96 +/- 0.21 | 90.3% +/- 1.2% | 97.0% +/- 1.0% | 100.0% +/- 0.0% |

Compared with the targeted SFT baseline, the replicated KL-RL polish raises
greedy general accuracy from 87.4% to 90.7% on average while keeping sampling
diversity high enough for pass@8 to remain 97.0%.
