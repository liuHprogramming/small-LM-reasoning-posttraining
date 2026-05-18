from scripts.export_failure_cases import (
    CaseComparison,
    CasePrediction,
    format_accuracy_table,
    format_summary_table,
)


def test_format_summary_table_marks_correct_and_wrong() -> None:
    report = format_summary_table(
        [
            CaseComparison(
                question="What is 2 + 53?",
                target=55,
                category="mixed digit",
                predictions=[
                    CasePrediction("old", 58, False, "Answer: 58\n"),
                    CasePrediction("targeted", 55, True, "Answer: 55\n"),
                ],
            )
        ]
    )

    assert "| What is 2 + 53? | 55 | mixed digit | 58 (wrong) | 55 (correct) |" in report


def test_format_accuracy_table_counts_each_model() -> None:
    report = format_accuracy_table(
        [
            CaseComparison(
                question="What is 1 + 2?",
                target=3,
                category="easy",
                predictions=[
                    CasePrediction("a", 3, True, "Answer: 3\n"),
                    CasePrediction("b", 4, False, "Answer: 4\n"),
                ],
            ),
            CaseComparison(
                question="What is 2 + 2?",
                target=4,
                category="easy",
                predictions=[
                    CasePrediction("a", 5, False, "Answer: 5\n"),
                    CasePrediction("b", 4, True, "Answer: 4\n"),
                ],
            ),
        ]
    )

    assert "| a | 1/2 (50.0%) |" in report
    assert "| b | 1/2 (50.0%) |" in report
