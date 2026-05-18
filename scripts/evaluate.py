from __future__ import annotations

import argparse
from pathlib import Path

from reasoning_rl.eval import evaluate_checkpoint


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=Path("runs/eval/metrics.json"))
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
    result = evaluate_checkpoint(
        checkpoint_path=args.checkpoint,
        config_path=args.config,
        out_path=args.out,
        dataset=args.dataset,
        eval_examples=args.eval_examples,
        device=args.device,
    )
    print(
        f"accuracy={result.accuracy:.3f} "
        f"correct={result.correct}/{result.total} "
        f"parse_failures={result.parse_failures}"
    )


if __name__ == "__main__":
    main()
