from __future__ import annotations

import argparse
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from reasoning_rl.checkpoint import save_checkpoint
from reasoning_rl.config import ExperimentConfig, save_experiment_config
from reasoning_rl.data import CausalTextDataset, make_math_examples
from reasoning_rl.model import TransformerConfig, TransformerLM
from reasoning_rl.tokenizer import ByteTokenizer


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", type=Path, default=Path("runs/base"))
    parser.add_argument("--steps", type=int, default=500)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--context-length", type=int, default=128)
    parser.add_argument("--d-model", type=int, default=256)
    parser.add_argument("--n-layers", type=int, default=4)
    parser.add_argument("--n-heads", type=int, default=4)
    parser.add_argument("--d-ff", type=int, default=1024)
    parser.add_argument("--dropout", type=float, default=0.1)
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
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--device", type=str, default="cpu")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(args.seed)

    tokenizer = ByteTokenizer()
    model_config = TransformerConfig(
        vocab_size=tokenizer.vocab_size,
        context_length=args.context_length,
        d_model=args.d_model,
        n_layers=args.n_layers,
        n_heads=args.n_heads,
        d_ff=args.d_ff,
        dropout=args.dropout,
    )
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
        model=model_config,
    )
    save_experiment_config(experiment_config, args.out_dir / "config.json")

    examples = make_math_examples(
        dataset=experiment_config.dataset,
        n=experiment_config.train_examples,
        max_value=experiment_config.max_value,
        seed=experiment_config.seed,
        curriculum_mix=experiment_config.curriculum_mix,
    )
    text = "\n".join(example.as_text() for example in examples)
    dataset = CausalTextDataset(text, tokenizer, context_length=args.context_length)
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True, drop_last=True)

    model = TransformerLM(model_config).to(experiment_config.device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=experiment_config.lr,
        betas=(0.9, 0.95),
        weight_decay=experiment_config.weight_decay,
    )

    step = 0
    model.train()
    progress = tqdm(total=args.steps, desc="training")
    while step < args.steps:
        for input_ids, labels in loader:
            input_ids = input_ids.to(experiment_config.device)
            labels = labels.to(experiment_config.device)

            _, loss = model(input_ids, labels)
            assert loss is not None
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=experiment_config.grad_clip)
            optimizer.step()

            step += 1
            progress.set_postfix(loss=f"{loss.item():.4f}")
            progress.update(1)
            if step >= args.steps:
                break

    save_checkpoint(model, args.out_dir / "base_model.pt")


if __name__ == "__main__":
    main()
