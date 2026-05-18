from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path

from reasoning_rl.checkpoint import load_checkpoint
from reasoning_rl.config import load_experiment_config
from reasoning_rl.data import MathExample, make_math_examples
from reasoning_rl.eval import format_prompt, generate_completion
from reasoning_rl.model import TransformerLM
from reasoning_rl.reward import RewardConfig, score_math_completion
from reasoning_rl.tokenizer import ByteTokenizer


@dataclass(frozen=True)
class SamplingEvalResult:
    pass_at_k: float
    greedy_accuracy: float
    mean_reward: float
    parse_rate: float
    correct: int
    total: int
    k: int
    samples: list[dict[str, object]]


def evaluate_sampling(
    model: TransformerLM,
    tokenizer: ByteTokenizer,
    examples: list[MathExample],
    device: str,
    k: int,
    temperature: float,
    top_k: int | None,
    max_new_tokens: int = 80,
    sample_limit: int = 20,
    reward_config: RewardConfig = RewardConfig(),
) -> SamplingEvalResult:
    pass_count = 0
    greedy_correct = 0
    reward_sum = 0.0
    parse_count = 0
    sample_rows: list[dict[str, object]] = []

    for example in examples:
        prompt = format_prompt(example)
        completions = []
        any_correct = False

        greedy_completion = generate_completion(
            model=model,
            tokenizer=tokenizer,
            prompt=prompt,
            device=device,
            max_new_tokens=max_new_tokens,
            temperature=0.0,
            top_k=None,
        )
        greedy_score = score_math_completion(greedy_completion, example.answer, reward_config)
        greedy_correct += int(greedy_score.is_correct)

        for _ in range(k):
            completion = generate_completion(
                model=model,
                tokenizer=tokenizer,
                prompt=prompt,
                device=device,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                top_k=top_k,
            )
            score = score_math_completion(completion, example.answer, reward_config)
            any_correct = any_correct or score.is_correct
            reward_sum += score.reward
            parse_count += int(score.is_parseable)

            if len(sample_rows) < sample_limit:
                completions.append(
                    {
                        "completion": completion,
                        "predicted": score.predicted,
                        "reward": score.reward,
                        "correct": score.is_correct,
                    }
                )

        pass_count += int(any_correct)
        if len(sample_rows) < sample_limit:
            sample_rows.append(
                {
                    "question": example.question,
                    "target": example.answer,
                    "greedy_completion": greedy_completion,
                    "greedy_predicted": greedy_score.predicted,
                    "greedy_correct": greedy_score.is_correct,
                    "samples": completions,
                }
            )

    total = len(examples)
    total_samples = total * k
    return SamplingEvalResult(
        pass_at_k=pass_count / total if total else 0.0,
        greedy_accuracy=greedy_correct / total if total else 0.0,
        mean_reward=reward_sum / total_samples if total_samples else 0.0,
        parse_rate=parse_count / total_samples if total_samples else 0.0,
        correct=pass_count,
        total=total,
        k=k,
        samples=sample_rows,
    )


def evaluate_sampling_checkpoint(
    checkpoint_path: Path,
    config_path: Path,
    out_path: Path,
    k: int,
    temperature: float,
    top_k: int | None,
    dataset: str | None = None,
    eval_examples: int | None = None,
    device: str | None = None,
) -> SamplingEvalResult:
    experiment_config = load_experiment_config(config_path)
    eval_device = device or experiment_config.device
    examples = make_math_examples(
        dataset=dataset or experiment_config.dataset,
        n=eval_examples or experiment_config.eval_examples,
        max_value=experiment_config.max_value,
        seed=experiment_config.seed + 1,
        curriculum_mix=None,
    )
    model, tokenizer = load_checkpoint(checkpoint_path, eval_device)
    result = evaluate_sampling(
        model=model,
        tokenizer=tokenizer,
        examples=examples,
        device=eval_device,
        k=k,
        temperature=temperature,
        top_k=top_k,
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(asdict(result), indent=2) + "\n")
    return result
