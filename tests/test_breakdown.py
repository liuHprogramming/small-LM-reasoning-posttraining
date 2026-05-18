from reasoning_rl.breakdown import bucket_names, parse_addition_question
from reasoning_rl.data import MathExample


def test_parse_addition_question_features() -> None:
    features = parse_addition_question("What is 97 + 8?")
    assert features.left == 97
    assert features.right == 8
    assert features.has_carry
    assert features.has_two_digit_operand
    assert features.sum_ge_100


def test_bucket_names_single_digit() -> None:
    example = MathExample("What is 2 + 9?", "2 + 9 = 11.", 11)
    assert bucket_names(example) == ["all", "single_digit", "sum_lt_100"]


def test_bucket_names_two_digit_with_carry() -> None:
    example = MathExample("What is 83 + 48?", "83 + 48 = 131.", 131)
    assert bucket_names(example) == ["all", "two_digit_with_carry", "sum_ge_100"]
