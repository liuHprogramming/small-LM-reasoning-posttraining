from __future__ import annotations

import argparse
import json
from pathlib import Path


DATASET_LABELS = {
    "single_digit": "Single Digit",
    "no_carry": "No Carry",
    "with_carry": "With Carry",
    "addition": "General Addition",
}


DEFAULT_RUNS = {
    "Base random addition": Path("runs/base_addition_1k"),
    "SFT random addition": Path("runs/sft_reasoning_1k"),
    "Single digit SFT": Path("runs/sft_single_digit_500"),
    "No-carry only": Path("runs/sft_no_carry_from_single_700"),
    "Equal mixed replay": Path("runs/sft_mixed_from_single_700"),
    "Weighted 20/60/20": Path("runs/sft_weighted_mix_20_60_20"),
    "Weighted 15/35/50": Path("runs/sft_weighted_mix_15_35_50"),
}


def read_accuracy(path: Path) -> str:
    if not path.exists():
        return "-"
    data = json.loads(path.read_text())
    return f"{100 * data['accuracy']:.1f}%"


def row_for_run(name: str, run_dir: Path) -> list[str]:
    generic_metrics = run_dir / "metrics.json"
    return [
        name,
        read_accuracy(run_dir / "metrics_single_digit.json"),
        read_accuracy(run_dir / "metrics_no_carry.json"),
        read_accuracy(run_dir / "metrics_with_carry.json"),
        read_accuracy(run_dir / "metrics_addition.json")
        if (run_dir / "metrics_addition.json").exists()
        else read_accuracy(generic_metrics),
    ]


def format_markdown_table(rows: list[list[str]]) -> str:
    header = ["Run", "Single Digit", "No Carry", "With Carry", "General Addition"]
    lines = [
        "| " + " | ".join(header) + " |",
        "|---|---:|---:|---:|---:|",
    ]
    for row in rows:
        lines.append("| " + " | ".join(row) + " |")
    return "\n".join(lines)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=Path("results_summary.md"))
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    rows = [row_for_run(name, run_dir) for name, run_dir in DEFAULT_RUNS.items()]
    table = format_markdown_table(rows)
    args.out.write_text(table + "\n")
    print(table)


if __name__ == "__main__":
    main()
