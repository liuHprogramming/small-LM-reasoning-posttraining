# Experiments

This project studies reasoning post-training for a small Transformer language
model trained from scratch. The main finding so far is that arithmetic
performance depends much more on curriculum design than on applying RL
immediately after a weak SFT baseline.

## Core Question

Can a small Transformer learn arithmetic reasoning through supervised
finetuning and reinforcement learning, and what training strategy prevents the
model from learning only answer format or forgetting earlier skills?

## Experimental Setup

- Model: causal Transformer LM, byte-level tokenizer.
- Task: synthetic addition reasoning traces.
- Metrics: exact-answer greedy accuracy, pass@k sampling accuracy, parse rate.
- Evaluation slices:
  - single-digit addition
  - two-digit addition without ones carry
  - two-digit addition with ones carry
  - general random addition

## Main Results

| Run | Single Digit | No Carry | With Carry | General Addition |
|---|---:|---:|---:|---:|
| Base random addition | - | - | - | 1.0% |
| SFT random addition | - | - | - | 7.5% |
| Single digit SFT | - | - | - | 79.5% |
| No-carry only | 1.0% | 99.0% | 0.5% | 43.0% |
| Equal mixed replay | 93.5% | 15.5% | 6.0% | 5.5% |
| Weighted 20/60/20 | 97.0% | 90.0% | 37.5% | 48.5% |
| Weighted 15/35/50 | 100.0% | 89.0% | 91.5% | 73.5% |
| Old-mix continuation control | - | - | - | 80.8% |
| Targeted mixed-digit continuation | - | - | - | 87.4% |
| RL polish from targeted SFT | - | - | - | 90.2% |
| KL-regularized RL polish | - | - | - | 91.6% |

## Multi-Seed Control

To test whether the improvement comes from targeted mixed-digit data rather
than simply from more SFT steps, both continuations were repeated from the same
weighted 15/35/50 checkpoint with seeds 0, 1, and 2.

| Method | Seeds | General Accuracy | sum < 100 Accuracy | Mean Absolute Error |
|---|---:|---:|---:|---:|
| old 15/35/50 mix | 3 | 80.7% +/- 0.4% | 64.8% +/- 1.0% | 8.56 +/- 0.23 |
| targeted mixed-digit mix | 3 | 87.7% +/- 1.3% | 85.4% +/- 0.8% | 1.29 +/- 0.06 |

Per-seed general accuracy:

| Seed | Old Mix | Targeted Mix | Gain |
|---:|---:|---:|---:|
| 0 | 80.8% | 87.4% | +6.6 |
| 1 | 81.0% | 89.2% | +8.2 |
| 2 | 80.2% | 86.6% | +6.4 |

## Sampling Results

Best checkpoint: `runs/sft_weighted_mix_15_35_50/sft_model.pt`.

| Dataset | Greedy | Pass@8 | Parse Rate |
|---|---:|---:|---:|
| General addition | 75.0% | 78.0% | 100.0% |
| Two-digit no carry | 84.0% | 95.0% | 100.0% |
| Two-digit with carry | 92.0% | 100.0% | 100.0% |

## Error Breakdown

Breakdown for the best checkpoint on 500 general-addition examples:

| Bucket | Accuracy | Correct | Mean Absolute Error |
|---|---:|---:|---:|
| all | 76.6% | 383/500 | 11.31 |
| single digit | 100.0% | 4/4 | 0.00 |
| sum >= 100 | 90.3% | 232/257 | 2.56 |
| sum < 100 | 62.1% | 151/243 | 20.58 |
| two digit no carry | 75.3% | 217/288 | 7.37 |
| two digit with carry | 77.9% | 162/208 | 17.00 |

The main remaining weakness is not simply carry. Several failures involve
one-digit plus two-digit cases, such as `97 + 8` and `62 + 3`, which are not
represented cleanly by the current curriculum buckets. This suggests the next
data improvement should add explicit mixed-digit categories.

After adding explicit one-digit plus two-digit buckets and continuing SFT from
the weighted 15/35/50 checkpoint, general accuracy rose to 87.4% on 500
examples:

| Bucket | Accuracy | Correct | Mean Absolute Error |
|---|---:|---:|---:|
| all | 87.4% | 437/500 | 1.27 |
| single digit | 100.0% | 4/4 | 0.00 |
| sum >= 100 | 89.1% | 229/257 | 1.19 |
| sum < 100 | 85.6% | 208/243 | 1.35 |
| two digit no carry | 88.2% | 254/288 | 1.12 |
| two digit with carry | 86.1% | 179/208 | 1.50 |

This directly improves the earlier failure mode: `sum < 100` accuracy increased
from 62.1% to 85.6%, and overall mean absolute error dropped from 11.31 to
1.27.

Control experiment: continuing from the same checkpoint for the same 500 SFT
steps with the old 15/35/50 mix also improved general accuracy, but only to
80.8%. The control still struggled on `sum < 100`, which supports the claim
that explicit mixed-digit data solved a specific discovered failure mode rather
than merely benefiting from more training.

| Continuation | General Accuracy | sum < 100 | Mean Absolute Error | Greedy@100 | Pass@8 |
|---|---:|---:|---:|---:|---:|
| old 15/35/50 mix | 80.8% | 65.8% | 8.32 | 77.0% | 81.0% |
| targeted mixed-digit mix | 87.4% | 85.6% | 1.27 | 81.0% | 99.0% |

## RL Polishing

A short 100-step REINFORCE-style polish was run from the targeted mixed-digit
SFT checkpoint. This improved greedy general accuracy, but pass@8 decreased
relative to the SFT checkpoint, which suggests RL is useful as a polishing step
but should be stabilized with KL regularization before longer runs.

| Model | General Accuracy | sum < 100 | Mean Absolute Error | Greedy@100 | Pass@8 | Parse Rate |
|---|---:|---:|---:|---:|---:|---:|
| targeted SFT | 87.4% | 85.6% | 1.27 | 81.0% | 99.0% | 100.0% |
| RL polish, 100 steps | 90.2% | 85.6% | 0.98 | 89.0% | 96.0% | 100.0% |
| KL RL polish, 100 steps | 91.6% | 87.7% | 0.77 | 89.0% | 98.0% | 100.0% |
| KL RL + copy penalty, 100 steps | 92.0% | 88.9% | 0.85 | 89.0% | 98.0% | 100.0% |

The KL run used the targeted SFT checkpoint as a frozen reference with
`kl_beta=0.05`. It improved greedy accuracy over unregularized RL while
recovering most of the lost pass@8 sampling diversity.

The KL-regularized RL polish was then repeated across three seeds:

| Seed | General Accuracy | sum < 100 | Mean Absolute Error | Greedy@100 | Pass@8 | Parse Rate |
|---:|---:|---:|---:|---:|---:|---:|
| 0 | 91.6% | 87.7% | 0.77 | 89.0% | 98.0% | 100.0% |
| 1 | 90.4% | 84.9% | 1.18 | 91.0% | 97.0% | 100.0% |
| 2 | 90.2% | 86.5% | 0.92 | 91.0% | 96.0% | 100.0% |
| mean +/- std | 90.7% +/- 0.8% | 86.4% +/- 1.4% | 0.96 +/- 0.21 | 90.3% +/- 1.2% | 97.0% +/- 1.0% | 100.0% +/- 0.0% |

This makes the RL result more credible: all three KL runs beat the targeted SFT
checkpoint on greedy general accuracy, while preserving a high pass@8 rate and
perfect answer parsing.

### KL-Beta Sweep

A single-seed beta sweep tested whether the KL regularization strength was a
fragile hyperparameter. All runs used the same targeted SFT initialization,
same frozen KL reference, and the same 100-step RL budget.

| KL Beta | General Accuracy | sum < 100 | Mean Absolute Error | Greedy@100 | Pass@8 | Parse Rate |
|---:|---:|---:|---:|---:|---:|---:|
| 0.02 | 91.4% | 87.7% | 0.80 | 88.0% | 98.0% | 100.0% |
| 0.05 | 91.6% | 87.7% | 0.77 | 89.0% | 98.0% | 100.0% |
| 0.10 | 91.6% | 87.7% | 0.81 | 89.0% | 100.0% | 100.0% |

Within this range, KL-regularized RL is not highly sensitive to beta. The
strongest setting by pass@8 was `kl_beta=0.10`, while `0.05` had the lowest
mean absolute error. This supports using `0.05` or `0.10` as stable defaults
for the next scale-up experiment.

### Copy-Consistency Reward

The qualitative export showed that some failures were not just wrong sums: the
model sometimes rewrote operands in the reasoning trace, such as turning
`2 + 53` into `2 + 63 = 65`. A copy-consistency penalty was added to the RL
reward, subtracting `0.2` when the first addition expression in the completion
does not match the original prompt operands.

| Model | General Accuracy | sum < 100 | Mean Absolute Error | Greedy@100 | Pass@8 | Parse Rate |
|---|---:|---:|---:|---:|---:|---:|
| KL RL polish, beta=0.05 | 91.6% | 87.7% | 0.77 | 89.0% | 98.0% | 100.0% |
| KL RL + copy penalty | 92.0% | 88.9% | 0.85 | 89.0% | 98.0% | 100.0% |

The copy penalty improved aggregate held-out accuracy and low-sum accuracy in
the first run without reducing pass@8. Multi-seed validation was then run:

| Seed | General Accuracy | sum < 100 | Mean Absolute Error | Greedy@100 | Pass@8 | Parse Rate |
|---:|---:|---:|---:|---:|---:|---:|
| 0 | 92.0% | 88.9% | 0.85 | 89.0% | 98.0% | 100.0% |
| 1 | 90.0% | 84.9% | 1.22 | 91.0% | 98.0% | 100.0% |
| 2 | 89.6% | 86.5% | 1.12 | 89.0% | 93.0% | 100.0% |
| mean +/- std | 90.5% +/- 1.3% | 86.8% +/- 2.0% | 1.06 +/- 0.19 | 89.7% +/- 1.2% | 96.3% +/- 2.9% | 100.0% +/- 0.0% |

The multi-seed result is useful but not a clear improvement over plain KL-RL,
which reached 90.7% +/- 0.8% general accuracy. The copy penalty is therefore
best framed as a diagnostic and promising research direction, not the final
headline method.

## Qualitative Failure Cases

The report now includes a qualitative export at
`reports/failure_cases.md`. These cases were selected from the old-curriculum
continuation's held-out failures, so they are a stress test rather than a
representative accuracy estimate.

| Model | Selected-Case Accuracy |
|---|---:|
| Old curriculum continuation | 0/12 |
| Targeted mixed-digit SFT | 4/12 |
| KL-RL polish, beta=0.05 | 4/12 |

The examples show that targeted mixed-digit data fixes several corrupted
formats, such as `62 + 3`, `9 + 10`, and `65 + 44`. They also reveal a sharper
remaining problem: the model often preserves the answer format but substitutes
nearby digits, e.g. predicting `3 + 83 = 96` or rewriting `2 + 53` as
`2 + 63 = 65`. This makes the next research target concrete: reduce digit-copy
and operand-corruption errors, not just raise aggregate accuracy.

## Findings

1. Random two-digit arithmetic is too hard for the tiny model at the start.
   Early SFT learns the answer format but not reliable arithmetic.

2. Pass@k analysis showed that some correct answers existed in the sampling
   distribution before greedy accuracy improved, which motivated reward-based
   training.

3. Naive single-task continuation causes catastrophic forgetting. Training
   `single_digit -> no_carry` reached 99.0% no-carry accuracy but collapsed to
   1.0% on single-digit addition.

4. Equal replay prevents forgetting but under-trains harder skills.

5. Weighted curriculum replay is the strongest broad method so far. The
   15/35/50 mix preserves easy skills while sharply improving carry and general
   addition.

6. Aggregate accuracy hides important structure. The best model is much better
   on sums above 100 than sums below 100, and mixed one-digit/two-digit cases
   remain a distinct failure mode.

7. Targeted data refinement can solve a discovered error mode. Adding
   mixed-digit buckets improved general addition from 76.6% to 87.4% on the
   same 500-example evaluation protocol, while a matched old-curriculum
   continuation reached only 80.8%.

8. The targeted improvement is robust across seeds. Across three seeds, the
   targeted curriculum improved general accuracy by about 7 points and
   low-sum accuracy by about 21 points over the matched continuation control.

9. RL can polish a strong SFT checkpoint. A short RL run improved greedy
   general accuracy from 87.4% to 90.2%, but the lower pass@8 shows why the next
   RL version should include KL regularization against the SFT checkpoint.

10. KL-regularized RL is the strongest post-training strategy so far. Across
    three seeds, 100 RL steps reached 90.7% +/- 0.8% general accuracy while
    keeping parse rate at 100% and pass@8 at 97.0% +/- 1.0%.

11. KL-regularized RL is stable across a small beta sweep. For `kl_beta` values
    from 0.02 to 0.10, single-seed general accuracy stayed between 91.4% and
    91.6%, with pass@8 between 98.0% and 100.0%.

12. Qualitative exports expose the remaining failure mode. The strongest models
    usually keep the answer format, but still make digit-copy and
    operand-corruption errors on adversarial mixed-digit prompts.

13. A copy-consistency reward is informative but not yet a robust improvement.
    It reached 92.0% in one seed, but across three seeds averaged 90.5% +/-
    1.3%, roughly matching plain KL-RL rather than clearly beating it.

## Current Interpretation

The strongest contribution is not that RL alone improves arithmetic. The
stronger result is that curriculum and replay are necessary before RL becomes a
stable tool for reasoning. In this small-model setting, weighted curriculum SFT
does most of the useful work, while RL is better framed as a possible polishing
step after the model already samples correct answers.

## Next Experiments

1. Add targeted data for the remaining adversarial mixed-digit cases.
2. Scale to a larger model or GPU-backed training only after the local protocol
   is stable.
