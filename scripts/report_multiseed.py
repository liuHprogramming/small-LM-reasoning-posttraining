from __future__ import annotations

import argparse
import json
import statistics
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class RunSpec:
    method: str
    seed: int
    path: Path


@dataclass(frozen=True)
class RunMetrics:
    method: str
    seed: int
    general_accuracy: float
    low_sum_accuracy: float
    mean_abs_error: float


DEFAULT_RUNS = [
    RunSpec("old 15/35/50 mix", 0, Path("runs/sft_control_old_mix_continuation")),
    RunSpec("targeted mixed-digit mix", 0, Path("runs/sft_targeted_mixed_digit")),
    RunSpec("old 15/35/50 mix", 1, Path("runs/sft_control_old_mix_seed1")),
    RunSpec("targeted mixed-digit mix", 1, Path("runs/sft_targeted_mixed_digit_seed1")),
    RunSpec("old 15/35/50 mix", 2, Path("runs/sft_control_old_mix_seed2")),
    RunSpec("targeted mixed-digit mix", 2, Path("runs/sft_targeted_mixed_digit_seed2")),
]


def read_metrics(spec: RunSpec, filename: str) -> RunMetrics:
    path = spec.path / filename
    if not path.exists():
        raise FileNotFoundError(f"missing result file: {path}")

    data = json.loads(path.read_text())
    buckets = data["buckets"]
    return RunMetrics(
        method=spec.method,
        seed=spec.seed,
        general_accuracy=buckets["all"]["accuracy"],
        low_sum_accuracy=buckets["sum_lt_100"]["accuracy"],
        mean_abs_error=buckets["all"]["mean_abs_error"],
    )


def mean_std(values: list[float]) -> tuple[float, float]:
    if len(values) == 1:
        return values[0], 0.0
    return statistics.mean(values), statistics.stdev(values)


def format_percent(value: float) -> str:
    return f"{100 * value:.1f}%"


def format_percent_stat(values: list[float]) -> str:
    mean, std = mean_std(values)
    return f"{format_percent(mean)} +/- {100 * std:.1f}%"


def format_float_stat(values: list[float]) -> str:
    mean, std = mean_std(values)
    return f"{mean:.2f} +/- {std:.2f}"


def group_by_method(metrics: list[RunMetrics]) -> dict[str, list[RunMetrics]]:
    grouped: dict[str, list[RunMetrics]] = {}
    for metric in metrics:
        grouped.setdefault(metric.method, []).append(metric)
    return grouped


def format_summary_table(metrics: list[RunMetrics]) -> str:
    grouped = group_by_method(metrics)
    lines = [
        "| Method | Seeds | General Accuracy | sum < 100 Accuracy | Mean Absolute Error |",
        "|---|---:|---:|---:|---:|",
    ]
    for method, rows in grouped.items():
        rows = sorted(rows, key=lambda row: row.seed)
        lines.append(
            "| "
            + " | ".join(
                [
                    method,
                    str(len(rows)),
                    format_percent_stat([row.general_accuracy for row in rows]),
                    format_percent_stat([row.low_sum_accuracy for row in rows]),
                    format_float_stat([row.mean_abs_error for row in rows]),
                ]
            )
            + " |"
        )
    return "\n".join(lines)


def format_gain_table(metrics: list[RunMetrics], control_name: str, targeted_name: str) -> str:
    grouped = group_by_method(metrics)
    controls = {row.seed: row for row in grouped[control_name]}
    targeted = {row.seed: row for row in grouped[targeted_name]}
    seeds = sorted(set(controls) & set(targeted))

    lines = [
        "| Seed | Old Mix | Targeted Mix | Gain |",
        "|---:|---:|---:|---:|",
    ]
    for seed in seeds:
        control = controls[seed].general_accuracy
        target = targeted[seed].general_accuracy
        lines.append(
            f"| {seed} | {format_percent(control)} | {format_percent(target)} | "
            f"+{100 * (target - control):.1f} |"
        )
    return "\n".join(lines)


def format_report(metrics: list[RunMetrics]) -> str:
    title = "# Multi-Seed Curriculum Report"
    summary = format_summary_table(metrics)
    gains = format_gain_table(
        metrics,
        control_name="old 15/35/50 mix",
        targeted_name="targeted mixed-digit mix",
    )
    return (
        f"{title}\n\n"
        "Matched 500-step continuations from the same weighted 15/35/50 checkpoint.\n\n"
        "## Mean +/- Std\n\n"
        f"{summary}\n\n"
        "## Per-Seed General Accuracy\n\n"
        f"{gains}\n"
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--breakdown-file",
        default="breakdown_addition_500.json",
        help="Breakdown JSON filename inside each run directory.",
    )
    parser.add_argument("--out", type=Path, default=Path("runs/multiseed_summary.md"))
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    metrics = [read_metrics(spec, args.breakdown_file) for spec in DEFAULT_RUNS]
    report = format_report(metrics)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(report)
    print(report)


if __name__ == "__main__":
    main()
