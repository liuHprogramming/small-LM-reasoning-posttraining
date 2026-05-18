import json
from pathlib import Path

from scripts.build_report import (
    BetaSweepResult,
    RunFiles,
    aggregate,
    beta_sweep_table,
    build_report,
    read_run,
    write_bar_svg,
)


def write_run(path: Path, *, accuracy: float, low_sum: float, greedy: float | None = None) -> None:
    path.mkdir(parents=True)
    breakdown = {
        "buckets": {
            "all": {"accuracy": accuracy, "mean_abs_error": 1.25},
            "sum_lt_100": {"accuracy": low_sum},
            "sum_ge_100": {"accuracy": 0.90},
            "two_digit_no_carry": {"accuracy": 0.88},
            "two_digit_with_carry": {"accuracy": 0.82},
        }
    }
    (path / "breakdown_addition_500.json").write_text(json.dumps(breakdown))
    if greedy is not None:
        sampling = {
            "greedy_accuracy": greedy,
            "pass_at_k": 0.96,
            "parse_rate": 1.0,
        }
        (path / "sampling_addition_100_k8.json").write_text(json.dumps(sampling))


def test_read_run_and_aggregate_optional_sampling(tmp_path: Path) -> None:
    write_run(tmp_path / "seed0", accuracy=0.90, low_sum=0.84, greedy=0.88)
    write_run(tmp_path / "seed1", accuracy=0.92, low_sum=0.86, greedy=0.90)

    results = [
        read_run(RunFiles("method", tmp_path / "seed0", seed=0)),
        read_run(RunFiles("method", tmp_path / "seed1", seed=1)),
    ]
    summary = aggregate(results)[0]

    assert summary.name == "method"
    assert summary.seeds == 2
    assert summary.general_accuracy[0] == 0.91
    assert summary.greedy_accuracy is not None
    assert summary.greedy_accuracy[0] == 0.89


def test_build_report_links_figures(tmp_path: Path) -> None:
    write_run(tmp_path / "seed0", accuracy=0.90, low_sum=0.84)
    result = read_run(RunFiles("method", tmp_path / "seed0", seed=0))

    report = build_report(aggregate([result]), [Path("reports/figures/general_accuracy.svg")])

    assert "# Reasoning RL Report" in report
    assert "| method | 1 | 90.0% | 84.0% | 1.25 | - | - |" in report
    assert "[general_accuracy.svg](reports/figures/general_accuracy.svg)" in report


def test_beta_sweep_table_formats_key_metrics() -> None:
    table = beta_sweep_table(
        [
            BetaSweepResult(
                beta=0.02,
                general_accuracy=0.914,
                low_sum_accuracy=0.877,
                mean_abs_error=0.80,
                greedy_accuracy=0.88,
                pass_at_8=0.98,
                parse_rate=1.0,
            )
        ]
    )

    assert "| 0.02 | 91.4% | 87.7% | 0.80 | 88.0% | 98.0% | 100.0% |" in table


def test_write_bar_svg_escapes_labels(tmp_path: Path) -> None:
    out = tmp_path / "figure.svg"

    write_bar_svg(out, "A < B", [("x & y", 0.75)])

    text = out.read_text()
    assert "<svg" in text
    assert "A &lt; B" in text
    assert "x &amp; y" in text
    assert "75.0%" in text
