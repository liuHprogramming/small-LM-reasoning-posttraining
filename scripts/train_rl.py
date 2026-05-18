from __future__ import annotations

import argparse
import random
from pathlib import Path

import torch
from tqdm import tqdm

from reasoning_rl.checkpoint import load_checkpoint, save_checkpoint
from reasoning_rl.config import ExperimentConfig, save_experiment_config
from reasoning_rl.data import make_math_examples
from reasoning_rl.eval import format_prompt
from reasoning_rl.reward import RewardConfig
from reasoning_rl.rl import (
    kl_regularized_policy_gradient_loss,
    policy_gradient_loss,
    sample_policy_completion,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--init-checkpoint", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, default=Path("runs/rl"))
    parser.add_argument("--steps", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--train-examples", type=int, default=10_000)
    parser.add_argument("--max-value", type=int, default=99)
    parser.add_argument(
        "--dataset",
        choices=[
            "addition",
            "single_digit",
            "one_digit_plus_two_digit_no_carry",
            "one_digit_plus_two_digit_with_carry",
            "two_digit_no_carry",
            "two_digit_with_carry",
            "mixed_curriculum",
        ],
        default="addition",
    )
    parser.add_argument(
        "--curriculum-mix",
        type=str,
        default=None,
        help="Optional weighted mix, e.g. single_digit:0.2,two_digit_no_carry:0.5,two_digit_with_carry:0.3",
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--top-k", type=int, default=50)
    parser.add_argument("--max-new-tokens", type=int, default=80)
    parser.add_argument("--baseline-beta", type=float, default=0.9)
    parser.add_argument("--kl-checkpoint", type=Path, default=None)
    parser.add_argument("--kl-beta", type=float, default=0.0)
    parser.add_argument(
        "--operand-copy-penalty",
        type=float,
        default=0.0,
        help="Penalty applied when a completion rewrites the addition operands.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(args.seed)
    torch.manual_seed(args.seed)

    model, tokenizer = load_checkpoint(args.init_checkpoint, args.device)
    reference_model = None
    if args.kl_checkpoint is not None:
        reference_model, _ = load_checkpoint(args.kl_checkpoint, args.device)
        reference_model.eval()
        for parameter in reference_model.parameters():
            parameter.requires_grad_(False)

    experiment_config = ExperimentConfig(
        seed=args.seed,
        train_examples=args.train_examples,
        max_value=args.max_value,
        dataset=args.dataset,
        curriculum_mix=args.curriculum_mix,
        batch_size=args.batch_size,
        steps=args.steps,
        lr=args.lr,
        device=args.device,
        model=model.config,
    )
    save_experiment_config(experiment_config, args.out_dir / "config.json")

    examples = make_math_examples(
        dataset=experiment_config.dataset,
        n=experiment_config.train_examples,
        max_value=experiment_config.max_value,
        seed=experiment_config.seed,
        curriculum_mix=experiment_config.curriculum_mix,
    )
    reward_config = RewardConfig(operand_copy_penalty=args.operand_copy_penalty)
    top_k = args.top_k if args.top_k > 0 else None
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=experiment_config.lr,
        betas=(0.9, 0.95),
        weight_decay=experiment_config.weight_decay,
    )

    baseline = reward_config.parse_reward
    history_path = args.out_dir / "train_log.jsonl"
    progress = tqdm(total=args.steps, desc="rl")
    model.train()
    with history_path.open("w") as history:
        for step in range(args.steps):
            batch = rng.choices(examples, k=args.batch_size)
            samples = [
                sample_policy_completion(
                    model=model,
                    tokenizer=tokenizer,
                    prompt=format_prompt(example),
                    target=example.answer,
                    device=experiment_config.device,
                    reward_config=reward_config,
                    max_new_tokens=args.max_new_tokens,
                    temperature=args.temperature,
                    top_k=top_k,
                )
                for example in batch
            ]
            rewards = [sample.reward.reward for sample in samples]
            mean_reward = sum(rewards) / len(rewards)
            accuracy = sum(sample.reward.is_correct for sample in samples) / len(samples)
            parse_rate = sum(sample.reward.is_parseable for sample in samples) / len(samples)
            copy_rate = sum(
                sample.reward.operands_consistent is not False for sample in samples
            ) / len(samples)
            baseline = args.baseline_beta * baseline + (1 - args.baseline_beta) * mean_reward

            mean_kl = 0.0
            if reference_model is not None and args.kl_beta > 0:
                loss, mean_kl_tensor = kl_regularized_policy_gradient_loss(
                    model=model,
                    reference_model=reference_model,
                    tokenizer=tokenizer,
                    samples=samples,
                    baseline=baseline,
                    kl_beta=args.kl_beta,
                    device=experiment_config.device,
                )
                mean_kl = mean_kl_tensor.item()
            else:
                loss = policy_gradient_loss(
                    model=model,
                    tokenizer=tokenizer,
                    samples=samples,
                    baseline=baseline,
                    device=experiment_config.device,
                )
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=experiment_config.grad_clip)
            optimizer.step()

            history.write(
                (
                    f'{{"step": {step + 1}, "loss": {loss.item():.6f}, '
                    f'"mean_reward": {mean_reward:.6f}, "baseline": {baseline:.6f}, '
                    f'"accuracy": {accuracy:.6f}, "parse_rate": {parse_rate:.6f}, '
                    f'"copy_rate": {copy_rate:.6f}, "mean_kl": {mean_kl:.6f}}}\n'
                )
            )
            history.flush()
            progress.set_postfix(
                loss=f"{loss.item():.4f}",
                reward=f"{mean_reward:.3f}",
                acc=f"{accuracy:.2f}",
                copy=f"{copy_rate:.2f}",
                baseline=f"{baseline:.3f}",
                kl=f"{mean_kl:.4f}",
            )
            progress.update(1)

    save_checkpoint(model, args.out_dir / "rl_model.pt")


if __name__ == "__main__":
    main()
