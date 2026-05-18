from __future__ import annotations

import argparse
from pathlib import Path

from reasoning_rl.sampling_eval import evaluate_sampling_checkpoint


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=Path("runs/eval/sampling_metrics.json"))
    parser.add_argument("--k", type=int, default=8)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--top-k", type=int, default=50)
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
        default=None,
    )
    parser.add_argument("--eval-examples", type=int, default=None)
    parser.add_argument("--device", type=str, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    top_k = args.top_k if args.top_k > 0 else None
    result = evaluate_sampling_checkpoint(
        checkpoint_path=args.checkpoint,
        config_path=args.config,
        out_path=args.out,
        k=args.k,
        temperature=args.temperature,
        top_k=top_k,
        dataset=args.dataset,
        eval_examples=args.eval_examples,
        device=args.device,
    )
    print(
        f"pass@{result.k}={result.pass_at_k:.3f} "
        f"greedy={result.greedy_accuracy:.3f} "
        f"mean_reward={result.mean_reward:.3f} "
        f"parse_rate={result.parse_rate:.3f}"
    )


if __name__ == "__main__":
    main()
