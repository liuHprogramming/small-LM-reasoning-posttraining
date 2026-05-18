# Reasoning RL From Scratch

This project studies how a small Transformer language model trained from
scratch can acquire arithmetic reasoning through curriculum supervised
finetuning and reinforcement learning.

The project is inspired by Stanford CS336-style systems work: it combines a
from-scratch causal Transformer, byte-level tokenizer, synthetic reasoning data,
SFT, sampling evaluation, reward modeling, KL-regularized RL, multi-seed
controls, and qualitative failure analysis.

## Research Question

When does reasoning-oriented post-training improve a small language model, and
when does it only teach answer formatting or brittle templates?

The core finding is that **curriculum design matters more than applying RL
early**. RL becomes useful only after SFT has already placed correct answers in
the model's sampling distribution.

## Highlights

- Built a compact causal Transformer LM, tokenizer, training loops, and
  evaluation stack from scratch.
- Designed arithmetic curricula for single-digit, no-carry, carry, mixed-digit,
  and general addition tasks.
- Found a concrete failure mode: the model was much weaker on `sum < 100` and
  mixed one-digit/two-digit additions.
- Added targeted mixed-digit curriculum data and matched continuation controls.
- Evaluated with greedy accuracy, pass@8 sampling, parse rate, mean absolute
  error, error slices, qualitative examples, and multi-seed statistics.
- Added REINFORCE-style RL, KL-regularized RL, and a copy-consistency reward
  diagnostic.

## Headline Results

All headline numbers use held-out synthetic addition examples. Multi-seed
entries report mean +/- sample standard deviation.

| Method | Seeds | General Accuracy | sum < 100 | Mean Absolute Error | Greedy@100 | Pass@8 |
|---|---:|---:|---:|---:|---:|---:|
| Old curriculum continuation | 3 | 80.7% +/- 0.4% | 64.8% +/- 1.0% | 8.56 +/- 0.23 | 77.0% | 81.0% |
| Targeted mixed-digit SFT | 3 | 87.7% +/- 1.3% | 85.4% +/- 0.8% | 1.29 +/- 0.06 | 81.0% | 99.0% |
| Unregularized RL polish | 1 | 90.2% | 85.6% | 0.98 | 89.0% | 96.0% |
| KL-regularized RL polish | 3 | 90.7% +/- 0.8% | 86.4% +/- 1.4% | 0.96 +/- 0.21 | 90.3% +/- 1.2% | 97.0% +/- 1.0% |
| KL-RL + copy penalty | 3 | 90.5% +/- 1.3% | 86.8% +/- 2.0% | 1.06 +/- 0.19 | 89.7% +/- 1.2% | 96.3% +/- 2.9% |

The strongest robust result is **targeted curriculum SFT + KL-regularized RL**:
it improves general accuracy from the matched old-curriculum control's
80.7% to 90.7%, while preserving 100% answer parsing and high pass@8.

## Figures

![General addition accuracy](reports/figures/general_accuracy.svg)

![Error slice accuracy](reports/figures/error_slices.svg)

![Greedy accuracy vs pass@8](reports/figures/sampling_tradeoff.svg)

![KL beta sweep](reports/figures/kl_beta_sweep.svg)

## Method

### 1. From-scratch LM

The model is a small causal Transformer language model trained with a byte-level
tokenizer. The implementation includes model definition, checkpointing,
synthetic data generation, SFT, sampling evaluation, and RL utilities.

### 2. Curriculum SFT

Naive task continuation caused catastrophic forgetting: a model trained from
single-digit addition to no-carry two-digit addition reached high no-carry
accuracy but collapsed on earlier skills. Weighted replay helped, but the error
breakdown revealed a hidden weakness on mixed one-digit/two-digit examples.

The targeted curriculum added explicit mixed-digit buckets:

- one-digit plus two-digit without carry
- one-digit plus two-digit with carry
- two-digit without carry
- two-digit with carry
- replay of easier skills

This improved low-sum accuracy from 64.8% in the matched control to 85.4%
across three seeds.

### 3. Sampling Evaluation

Pass@8 measures whether the model can sample a correct answer even when greedy
decoding is wrong. This matters because RL is only useful when the policy
already assigns some probability to correct outputs. The targeted SFT model had
high pass@8, making it a better starting point for reward-based polishing.

### 4. KL-Regularized RL

The RL stage uses answer-verifier rewards with a KL penalty against the targeted
SFT checkpoint. This avoids drifting too far from the supervised model while
still nudging the policy toward higher-reward completions.

The KL beta sweep was stable:

| KL Beta | General Accuracy | sum < 100 | Mean Absolute Error | Greedy@100 | Pass@8 | Parse Rate |
|---:|---:|---:|---:|---:|---:|---:|
| 0.02 | 91.4% | 87.7% | 0.80 | 88.0% | 98.0% | 100.0% |
| 0.05 | 91.6% | 87.7% | 0.77 | 89.0% | 98.0% | 100.0% |
| 0.10 | 91.6% | 87.7% | 0.81 | 89.0% | 100.0% | 100.0% |

### 5. Qualitative Failure Analysis

The qualitative export compares old-curriculum failures against later
checkpoints. It shows that targeted SFT fixes several format-corruption
failures, but some hard mixed-digit prompts still produce digit substitution or
operand-copy errors.

Example:

| Prompt | Target | Old Curriculum | Targeted SFT | KL-RL |
|---|---:|---:|---:|---:|
| `What is 62 + 3?` | 65 | 95 | 65 | 65 |
| `What is 9 + 10?` | 19 | 98 | 19 | 19 |
| `What is 2 + 53?` | 55 | 58 | 45 | 65 |

See [reports/failure_cases.md](reports/failure_cases.md) for the full
comparison.

## Project Structure

```text
src/reasoning_rl/
  model.py          causal Transformer LM
  tokenizer.py      byte-level tokenizer
  data.py           arithmetic datasets and curriculum buckets
  eval.py           greedy generation and answer parsing
  sampling_eval.py  pass@k sampling metrics
  breakdown.py      error-slice evaluation
  reward.py         verifier reward and copy-consistency diagnostics
  rl.py             policy-gradient and KL-regularized losses

scripts/
  train_base.py
  train_sft.py
  train_rl.py
  evaluate.py
  evaluate_sampling.py
  evaluate_breakdown.py
  build_report.py
  export_failure_cases.py

reports/
  report.md
  failure_cases.md
  figures/*.svg
```

## Reproduce

Run tests:

```bash
PYTHONPATH=src .venv/bin/python -m pytest
```

Regenerate the report:

```bash
PYTHONPATH=src .venv/bin/python scripts/build_report.py
PYTHONPATH=src .venv/bin/python scripts/export_failure_cases.py
```

Evaluate a checkpoint:

```bash
PYTHONPATH=src .venv/bin/python scripts/evaluate_breakdown.py \
  --checkpoint runs/rl_targeted_kl_polish_100_b005/rl_model.pt \
  --config runs/rl_targeted_kl_polish_100_b005/config.json \
  --dataset addition \
  --eval-examples 500 \
  --out runs/rl_targeted_kl_polish_100_b005/breakdown_addition_500.json
```

Run a short KL-regularized RL polish:

```bash
PYTHONPATH=src .venv/bin/python scripts/train_rl.py \
  --init-checkpoint runs/sft_targeted_mixed_digit/sft_model.pt \
  --kl-checkpoint runs/sft_targeted_mixed_digit/sft_model.pt \
  --kl-beta 0.05 \
  --steps 100 \
  --batch-size 8 \
  --train-examples 10000 \
  --dataset addition \
  --lr 0.00001 \
  --temperature 0.8 \
  --top-k 50 \
  --seed 0 \
  --out-dir runs/rl_targeted_kl_polish_100_b005
```

## Limitations

- The task is synthetic arithmetic, not open-domain reasoning.
- The model is intentionally small and CPU-friendly.
- The copy-consistency reward was informative but did not robustly outperform
  plain KL-RL across seeds.
- Some adversarial mixed-digit cases still show digit substitution errors.
- Larger-scale training would be a useful extension, but it is not required for
  the current research story.

## Next Steps

- Add targeted adversarial mixed-digit data for remaining failure cases.
- Test whether copy-consistency rewards work better with targeted data.
- Scale model size or training length only after the local protocol remains
  stable under multi-seed validation.
- Write a short paper-style report from the existing experiment log.

## CV Bullets

- Built a from-scratch Transformer arithmetic reasoning pipeline with
  curriculum SFT, pass@k sampling evaluation, verifier rewards, KL-regularized
  RL, and multi-seed experiment tracking.
- Identified and fixed a mixed-digit arithmetic failure mode, improving
  held-out general addition accuracy from an 80.7% matched continuation control
  to 90.7% with KL-regularized RL.
- Developed reproducible evaluation reports with error-slice analysis,
  qualitative failure cases, KL-beta sweeps, and reward diagnostics.

