from __future__ import annotations

import argparse
import html
import json
import statistics
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class RunFiles:
    name: str
    path: Path
    seed: int | None = None
    breakdown_file: str = "breakdown_addition_500.json"
    sampling_file: str | None = "sampling_addition_100_k8.json"


@dataclass(frozen=True)
class RunResult:
    name: str
    seed: int | None
    general_accuracy: float
    low_sum_accuracy: float
    high_sum_accuracy: float
    no_carry_accuracy: float
    carry_accuracy: float
    mean_abs_error: float
    greedy_accuracy: float | None = None
    pass_at_8: float | None = None
    parse_rate: float | None = None


@dataclass(frozen=True)
class AggregateResult:
    name: str
    seeds: int
    general_accuracy: tuple[float, float]
    low_sum_accuracy: tuple[float, float]
    high_sum_accuracy: tuple[float, float]
    no_carry_accuracy: tuple[float, float]
    carry_accuracy: tuple[float, float]
    mean_abs_error: tuple[float, float]
    greedy_accuracy: tuple[float, float] | None = None
    pass_at_8: tuple[float, float] | None = None
    parse_rate: tuple[float, float] | None = None


@dataclass(frozen=True)
class BetaSweepSpec:
    beta: float
    path: Path


@dataclass(frozen=True)
class BetaSweepResult:
    beta: float
    general_accuracy: float
    low_sum_accuracy: float
    mean_abs_error: float
    greedy_accuracy: float
    pass_at_8: float
    parse_rate: float


DEFAULT_RUNS = [
    RunFiles("Old curriculum continuation", Path("runs/sft_control_old_mix_continuation"), seed=0),
    RunFiles("Old curriculum continuation", Path("runs/sft_control_old_mix_seed1"), seed=1),
    RunFiles("Old curriculum continuation", Path("runs/sft_control_old_mix_seed2"), seed=2),
    RunFiles("Targeted mixed-digit SFT", Path("runs/sft_targeted_mixed_digit"), seed=0),
    RunFiles("Targeted mixed-digit SFT", Path("runs/sft_targeted_mixed_digit_seed1"), seed=1),
    RunFiles("Targeted mixed-digit SFT", Path("runs/sft_targeted_mixed_digit_seed2"), seed=2),
    RunFiles("Unregularized RL polish", Path("runs/rl_targeted_polish_100"), seed=0),
    RunFiles("KL-regularized RL polish", Path("runs/rl_targeted_kl_polish_100_b005"), seed=0),
    RunFiles("KL-regularized RL polish", Path("runs/rl_targeted_kl_polish_100_b005_seed1"), seed=1),
    RunFiles("KL-regularized RL polish", Path("runs/rl_targeted_kl_polish_100_b005_seed2"), seed=2),
    RunFiles("KL-RL + copy penalty", Path("runs/rl_targeted_kl_copy_penalty_100_b005_p020"), seed=0),
    RunFiles("KL-RL + copy penalty", Path("runs/rl_targeted_kl_copy_penalty_100_b005_p020_seed1"), seed=1),
    RunFiles("KL-RL + copy penalty", Path("runs/rl_targeted_kl_copy_penalty_100_b005_p020_seed2"), seed=2),
]


DEFAULT_BETA_SWEEP = [
    BetaSweepSpec(0.02, Path("runs/rl_targeted_kl_polish_100_b002")),
    BetaSweepSpec(0.05, Path("runs/rl_targeted_kl_polish_100_b005")),
    BetaSweepSpec(0.10, Path("runs/rl_targeted_kl_polish_100_b010")),
]


def mean_std(values: list[float]) -> tuple[float, float]:
    if not values:
        raise ValueError("cannot summarize an empty value list")
    if len(values) == 1:
        return values[0], 0.0
    return statistics.mean(values), statistics.stdev(values)


def pct(value: float) -> str:
    return f"{100 * value:.1f}%"


def stat_pct(stat: tuple[float, float]) -> str:
    mean, std = stat
    if std == 0:
        return pct(mean)
    return f"{pct(mean)} +/- {100 * std:.1f}%"


def stat_float(stat: tuple[float, float]) -> str:
    mean, std = stat
    if std == 0:
        return f"{mean:.2f}"
    return f"{mean:.2f} +/- {std:.2f}"


def read_json(path: Path) -> dict:
    if not path.exists():
        raise FileNotFoundError(f"missing report input: {path}")
    return json.loads(path.read_text())


def read_run(spec: RunFiles) -> RunResult:
    breakdown = read_json(spec.path / spec.breakdown_file)
    buckets = breakdown["buckets"]

    sampling = None
    if spec.sampling_file is not None and (spec.path / spec.sampling_file).exists():
        sampling = read_json(spec.path / spec.sampling_file)

    return RunResult(
        name=spec.name,
        seed=spec.seed,
        general_accuracy=buckets["all"]["accuracy"],
        low_sum_accuracy=buckets["sum_lt_100"]["accuracy"],
        high_sum_accuracy=buckets["sum_ge_100"]["accuracy"],
        no_carry_accuracy=buckets["two_digit_no_carry"]["accuracy"],
        carry_accuracy=buckets["two_digit_with_carry"]["accuracy"],
        mean_abs_error=buckets["all"]["mean_abs_error"],
        greedy_accuracy=None if sampling is None else sampling["greedy_accuracy"],
        pass_at_8=None if sampling is None else sampling["pass_at_k"],
        parse_rate=None if sampling is None else sampling["parse_rate"],
    )


def read_beta_sweep(spec: BetaSweepSpec) -> BetaSweepResult:
    breakdown = read_json(spec.path / "breakdown_addition_500.json")
    sampling = read_json(spec.path / "sampling_addition_100_k8.json")
    buckets = breakdown["buckets"]
    return BetaSweepResult(
        beta=spec.beta,
        general_accuracy=buckets["all"]["accuracy"],
        low_sum_accuracy=buckets["sum_lt_100"]["accuracy"],
        mean_abs_error=buckets["all"]["mean_abs_error"],
        greedy_accuracy=sampling["greedy_accuracy"],
        pass_at_8=sampling["pass_at_k"],
        parse_rate=sampling["parse_rate"],
    )


def aggregate(results: list[RunResult]) -> list[AggregateResult]:
    grouped: dict[str, list[RunResult]] = {}
    for result in results:
        grouped.setdefault(result.name, []).append(result)

    aggregates = []
    for name, rows in grouped.items():
        rows = sorted(rows, key=lambda row: -1 if row.seed is None else row.seed)
        aggregates.append(
            AggregateResult(
                name=name,
                seeds=len(rows),
                general_accuracy=mean_std([row.general_accuracy for row in rows]),
                low_sum_accuracy=mean_std([row.low_sum_accuracy for row in rows]),
                high_sum_accuracy=mean_std([row.high_sum_accuracy for row in rows]),
                no_carry_accuracy=mean_std([row.no_carry_accuracy for row in rows]),
                carry_accuracy=mean_std([row.carry_accuracy for row in rows]),
                mean_abs_error=mean_std([row.mean_abs_error for row in rows]),
                greedy_accuracy=optional_mean_std([row.greedy_accuracy for row in rows]),
                pass_at_8=optional_mean_std([row.pass_at_8 for row in rows]),
                parse_rate=optional_mean_std([row.parse_rate for row in rows]),
            )
        )
    return aggregates


def optional_mean_std(values: list[float | None]) -> tuple[float, float] | None:
    present = [value for value in values if value is not None]
    if not present:
        return None
    return mean_std(present)


def markdown_table(aggregates: list[AggregateResult]) -> str:
    lines = [
        "| Method | Seeds | General Accuracy | sum < 100 | Mean Absolute Error | Greedy@100 | Pass@8 |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for row in aggregates:
        lines.append(
            "| "
            + " | ".join(
                [
                    row.name,
                    str(row.seeds),
                    stat_pct(row.general_accuracy),
                    stat_pct(row.low_sum_accuracy),
                    stat_float(row.mean_abs_error),
                    "-" if row.greedy_accuracy is None else stat_pct(row.greedy_accuracy),
                    "-" if row.pass_at_8 is None else stat_pct(row.pass_at_8),
                ]
            )
            + " |"
        )
    return "\n".join(lines)


def slice_table(aggregates: list[AggregateResult]) -> str:
    lines = [
        "| Method | sum < 100 | sum >= 100 | No Carry | With Carry |",
        "|---|---:|---:|---:|---:|",
    ]
    for row in aggregates:
        lines.append(
            "| "
            + " | ".join(
                [
                    row.name,
                    stat_pct(row.low_sum_accuracy),
                    stat_pct(row.high_sum_accuracy),
                    stat_pct(row.no_carry_accuracy),
                    stat_pct(row.carry_accuracy),
                ]
            )
            + " |"
        )
    return "\n".join(lines)


def beta_sweep_table(results: list[BetaSweepResult]) -> str:
    lines = [
        "| KL Beta | General Accuracy | sum < 100 | Mean Absolute Error | Greedy@100 | Pass@8 | Parse Rate |",
        "|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in sorted(results, key=lambda result: result.beta):
        lines.append(
            "| "
            + " | ".join(
                [
                    f"{row.beta:.2f}",
                    pct(row.general_accuracy),
                    pct(row.low_sum_accuracy),
                    f"{row.mean_abs_error:.2f}",
                    pct(row.greedy_accuracy),
                    pct(row.pass_at_8),
                    pct(row.parse_rate),
                ]
            )
            + " |"
        )
    return "\n".join(lines)


def build_report(
    aggregates: list[AggregateResult],
    figures: list[Path],
    beta_sweep: list[BetaSweepResult] | None = None,
) -> str:
    figure_lines = "\n".join(f"- [{path.name}]({path.as_posix()})" for path in figures)
    beta_section = ""
    if beta_sweep is not None:
        beta_section = (
            "\n## KL-Beta Sweep\n\n"
            "Single-seed 100-step KL-regularized RL runs from the targeted SFT checkpoint.\n\n"
            f"{beta_sweep_table(beta_sweep)}\n"
        )
    return (
        "# Reasoning RL Report\n\n"
        "This report is generated from saved run JSON files. It summarizes the main "
        "curriculum and RL findings for the CS336 reasoning post-training project.\n\n"
        "## Headline Results\n\n"
        f"{markdown_table(aggregates)}\n\n"
        "## Error Slices\n\n"
        f"{slice_table(aggregates)}\n\n"
        "## Figures\n\n"
        f"{figure_lines}\n"
        "\n## Qualitative Cases\n\n"
        "- [failure_cases.md](failure_cases.md)\n"
        f"{beta_section}"
    )


def write_bar_svg(
    path: Path,
    title: str,
    values: list[tuple[str, float]],
    *,
    value_kind: str = "percent",
    width: int = 920,
    height: int = 420,
) -> None:
    margin_left = 190
    margin_right = 40
    margin_top = 70
    margin_bottom = 65
    plot_width = width - margin_left - margin_right
    plot_height = height - margin_top - margin_bottom
    max_value = max(value for _, value in values)
    axis_max = 1.0 if value_kind == "percent" else max_value * 1.15
    bar_gap = 16
    bar_height = (plot_height - bar_gap * (len(values) - 1)) / len(values)
    palette = ["#2f6f73", "#a83f39", "#7b6b2f", "#4f5f99", "#6b6f3f"]

    elements = [
        svg_text(24, 38, title, size=22, weight="700"),
        f'<line x1="{margin_left}" y1="{margin_top + plot_height}" '
        f'x2="{margin_left + plot_width}" y2="{margin_top + plot_height}" '
        'stroke="#222" stroke-width="1"/>',
    ]

    for index, (label, value) in enumerate(values):
        y = margin_top + index * (bar_height + bar_gap)
        bar_width = plot_width * value / axis_max
        color = palette[index % len(palette)]
        value_label = pct(value) if value_kind == "percent" else f"{value:.2f}"
        elements.extend(
            [
                svg_text(margin_left - 12, y + bar_height * 0.65, label, size=14, anchor="end"),
                f'<rect x="{margin_left}" y="{y:.1f}" width="{bar_width:.1f}" '
                f'height="{bar_height:.1f}" fill="{color}"/>',
                svg_text(margin_left + bar_width + 8, y + bar_height * 0.65, value_label, size=14),
            ]
        )

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(wrap_svg(width, height, elements))


def write_grouped_bar_svg(
    path: Path,
    title: str,
    groups: list[tuple[str, list[tuple[str, float]]]],
    *,
    width: int = 980,
    height: int = 460,
) -> None:
    margin_left = 80
    margin_right = 32
    margin_top = 72
    margin_bottom = 90
    plot_width = width - margin_left - margin_right
    plot_height = height - margin_top - margin_bottom
    group_width = plot_width / len(groups)
    bar_width = min(42, group_width / 4.2)
    colors = ["#2f6f73", "#a83f39", "#4f5f99"]

    elements = [
        svg_text(24, 38, title, size=22, weight="700"),
        f'<line x1="{margin_left}" y1="{margin_top + plot_height}" '
        f'x2="{margin_left + plot_width}" y2="{margin_top + plot_height}" '
        'stroke="#222" stroke-width="1"/>',
    ]
    for tick in range(0, 101, 20):
        y = margin_top + plot_height * (1 - tick / 100)
        elements.append(
            f'<line x1="{margin_left}" y1="{y:.1f}" x2="{margin_left + plot_width}" '
            'y2="{:.1f}" stroke="#ddd" stroke-width="1"/>'.format(y)
        )
        elements.append(svg_text(margin_left - 12, y + 4, f"{tick}%", size=12, anchor="end"))

    for group_index, (group_label, series) in enumerate(groups):
        base_x = margin_left + group_index * group_width + group_width / 2
        start_x = base_x - (len(series) * bar_width + (len(series) - 1) * 10) / 2
        for series_index, (series_label, value) in enumerate(series):
            bar_height = plot_height * value
            x = start_x + series_index * (bar_width + 10)
            y = margin_top + plot_height - bar_height
            elements.append(
                f'<rect x="{x:.1f}" y="{y:.1f}" width="{bar_width:.1f}" '
                f'height="{bar_height:.1f}" fill="{colors[series_index % len(colors)]}"/>'
            )
            elements.append(svg_text(x + bar_width / 2, y - 7, pct(value), size=11, anchor="middle"))
        elements.append(svg_text(base_x, margin_top + plot_height + 28, group_label, size=13, anchor="middle"))

    legend_x = margin_left
    legend_y = height - 28
    legend_items = groups[0][1]
    for index, (series_label, _) in enumerate(legend_items):
        x = legend_x + index * 235
        elements.append(f'<rect x="{x}" y="{legend_y - 12}" width="14" height="14" fill="{colors[index]}"/>')
        elements.append(svg_text(x + 22, legend_y, series_label, size=13))

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(wrap_svg(width, height, elements))


def svg_text(
    x: float,
    y: float,
    text: str,
    *,
    size: int = 12,
    weight: str = "400",
    anchor: str = "start",
) -> str:
    safe_text = html.escape(text)
    return (
        f'<text x="{x:.1f}" y="{y:.1f}" font-family="Inter, Arial, sans-serif" '
        f'font-size="{size}" font-weight="{weight}" text-anchor="{anchor}" '
        f'fill="#1f2424">{safe_text}</text>'
    )


def wrap_svg(width: int, height: int, elements: list[str]) -> str:
    body = "\n  ".join(elements)
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'viewBox="0 0 {width} {height}">\n'
        '<rect width="100%" height="100%" fill="#fbfaf7"/>\n'
        f"  {body}\n"
        "</svg>\n"
    )


def figure_paths(out_dir: Path) -> list[Path]:
    return [
        out_dir / "figures" / "general_accuracy.svg",
        out_dir / "figures" / "error_slices.svg",
        out_dir / "figures" / "sampling_tradeoff.svg",
        out_dir / "figures" / "kl_beta_sweep.svg",
    ]


def write_figures(
    out_dir: Path,
    aggregates: list[AggregateResult],
    beta_sweep: list[BetaSweepResult] | None = None,
) -> list[Path]:
    by_name = {row.name: row for row in aggregates}
    paths = figure_paths(out_dir)

    write_bar_svg(
        paths[0],
        "General Addition Accuracy",
        [(row.name, row.general_accuracy[0]) for row in aggregates],
    )
    write_grouped_bar_svg(
        paths[1],
        "Accuracy by Error Slice",
        [
            (
                "sum < 100",
                [
                    ("Old continuation", by_name["Old curriculum continuation"].low_sum_accuracy[0]),
                    ("Targeted SFT", by_name["Targeted mixed-digit SFT"].low_sum_accuracy[0]),
                    ("KL-RL", by_name["KL-regularized RL polish"].low_sum_accuracy[0]),
                ],
            ),
            (
                "sum >= 100",
                [
                    ("Old continuation", by_name["Old curriculum continuation"].high_sum_accuracy[0]),
                    ("Targeted SFT", by_name["Targeted mixed-digit SFT"].high_sum_accuracy[0]),
                    ("KL-RL", by_name["KL-regularized RL polish"].high_sum_accuracy[0]),
                ],
            ),
            (
                "with carry",
                [
                    ("Old continuation", by_name["Old curriculum continuation"].carry_accuracy[0]),
                    ("Targeted SFT", by_name["Targeted mixed-digit SFT"].carry_accuracy[0]),
                    ("KL-RL", by_name["KL-regularized RL polish"].carry_accuracy[0]),
                ],
            ),
        ],
    )
    sampling_rows = [
        row
        for row in aggregates
        if row.greedy_accuracy is not None and row.pass_at_8 is not None
    ]
    write_grouped_bar_svg(
        paths[2],
        "Greedy Accuracy vs Pass@8",
        [
            (
                row.name,
                [
                    ("Greedy@100", row.greedy_accuracy[0]),
                    ("Pass@8", row.pass_at_8[0]),
                ],
            )
            for row in sampling_rows
        ],
    )
    if beta_sweep is not None:
        write_grouped_bar_svg(
            paths[3],
            "KL-Beta Sweep",
            [
                (
                    f"beta={row.beta:.2f}",
                    [
                        ("General", row.general_accuracy),
                        ("Greedy@100", row.greedy_accuracy),
                        ("Pass@8", row.pass_at_8),
                    ],
                )
                for row in sorted(beta_sweep, key=lambda result: result.beta)
            ],
        )
    else:
        paths = paths[:-1]
    return paths


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", type=Path, default=Path("reports"))
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    results = [read_run(spec) for spec in DEFAULT_RUNS]
    beta_sweep = [read_beta_sweep(spec) for spec in DEFAULT_BETA_SWEEP]
    aggregates = aggregate(results)
    figures = write_figures(args.out_dir, aggregates, beta_sweep)
    report_figures = [path.relative_to(args.out_dir) for path in figures]
    report = build_report(aggregates, report_figures, beta_sweep)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    report_path = args.out_dir / "report.md"
    report_path.write_text(report)
    print(f"wrote {report_path}")
    for path in figures:
        print(f"wrote {path}")


if __name__ == "__main__":
    main()
