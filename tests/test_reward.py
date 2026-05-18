from reasoning_rl.reward import (
    RewardConfig,
    extract_addition_operands,
    operands_match,
    score_math_completion,
)


def test_score_math_completion_correct_answer() -> None:
    result = score_math_completion(" 2 + 3 = 5.\nAnswer: 5\n", 5, RewardConfig())
    assert result.reward == 1.0
    assert result.predicted == 5
    assert result.is_correct
    assert result.is_parseable


def test_score_math_completion_parseable_wrong_answer() -> None:
    result = score_math_completion(" 2 + 3 = 6.\nAnswer: 6\n", 5, RewardConfig())
    assert result.reward == 0.05
    assert result.predicted == 6
    assert not result.is_correct
    assert result.is_parseable


def test_score_math_completion_unparseable_answer() -> None:
    result = score_math_completion("I do not know.", 5, RewardConfig())
    assert result.reward == 0.0
    assert result.predicted is None
    assert not result.is_correct
    assert not result.is_parseable


def test_extract_addition_operands_reads_first_expression() -> None:
    assert extract_addition_operands("Question: What is 62 + 3?\nReasoning:") == (62, 3)
    assert extract_addition_operands(" 2 + 63 = 65.\nAnswer: 65\n") == (2, 63)


def test_operands_match_detects_copy_corruption() -> None:
    assert operands_match(" 62 + 3 = 65.\nAnswer: 65\n", (62, 3)) is True
    assert operands_match(" 2 + 63 = 65.\nAnswer: 65\n", (2, 53)) is False
    assert operands_match("Answer: 65\n", (2, 53)) is False
    assert operands_match("Answer: 65\n", None) is None


def test_score_math_completion_applies_operand_copy_penalty() -> None:
    result = score_math_completion(
        " 2 + 63 = 65.\nAnswer: 65\n",
        55,
        RewardConfig(operand_copy_penalty=0.2),
        expected_operands=(2, 53),
    )

    assert result.reward == -0.15000000000000002
    assert result.operands_consistent is False
