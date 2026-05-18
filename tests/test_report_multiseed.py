from scripts.report_multiseed import RunMetrics, format_report


def test_format_report_includes_summary_and_seed_gain() -> None:
    report = format_report(
        [
            RunMetrics("old 15/35/50 mix", 0, 0.8, 0.6, 8.0),
            RunMetrics("old 15/35/50 mix", 1, 0.82, 0.64, 8.4),
            RunMetrics("targeted mixed-digit mix", 0, 0.87, 0.85, 1.2),
            RunMetrics("targeted mixed-digit mix", 1, 0.89, 0.87, 1.4),
        ]
    )

    assert "| old 15/35/50 mix | 2 | 81.0% +/- 1.4%" in report
    assert "| targeted mixed-digit mix | 2 | 88.0% +/- 1.4%" in report
    assert "| 0 | 80.0% | 87.0% | +7.0 |" in report
