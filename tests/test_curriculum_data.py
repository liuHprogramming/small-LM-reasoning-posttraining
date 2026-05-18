from reasoning_rl.data import make_math_examples, parse_curriculum_mix


def _parse_operands(question: str) -> tuple[int, int]:
    left, right = question.removeprefix("What is ").removesuffix("?").split(" + ")
    return int(left), int(right)


def test_single_digit_examples_are_single_digit() -> None:
    examples = make_math_examples("single_digit", n=50, max_value=99, seed=0)
    assert all(example.answer <= 18 for example in examples)


def test_two_digit_no_carry_examples_have_no_ones_carry() -> None:
    examples = make_math_examples("two_digit_no_carry", n=50, max_value=99, seed=0)
    for example in examples:
        left, right = _parse_operands(example.question)
        assert left % 10 + right % 10 < 10


def test_two_digit_with_carry_examples_have_ones_carry() -> None:
    examples = make_math_examples("two_digit_with_carry", n=50, max_value=99, seed=0)
    for example in examples:
        left, right = _parse_operands(example.question)
        assert left % 10 + right % 10 >= 10


def test_one_digit_plus_two_digit_no_carry_examples_have_mixed_operands() -> None:
    examples = make_math_examples("one_digit_plus_two_digit_no_carry", n=50, max_value=99, seed=0)
    for example in examples:
        left, right = _parse_operands(example.question)
        assert sorted([left < 10, right < 10]) == [False, True]
        assert left % 10 + right % 10 < 10


def test_one_digit_plus_two_digit_with_carry_examples_have_mixed_operands() -> None:
    examples = make_math_examples("one_digit_plus_two_digit_with_carry", n=50, max_value=99, seed=0)
    for example in examples:
        left, right = _parse_operands(example.question)
        assert sorted([left < 10, right < 10]) == [False, True]
        assert left % 10 + right % 10 >= 10


def test_parse_curriculum_mix_normalizes_weights() -> None:
    mix = parse_curriculum_mix("single_digit:1,two_digit_no_carry:3")
    assert mix == [("single_digit", 0.25), ("two_digit_no_carry", 0.75)]


def test_weighted_curriculum_creates_requested_number_of_examples() -> None:
    examples = make_math_examples(
        "mixed_curriculum",
        n=37,
        max_value=99,
        seed=0,
        curriculum_mix="single_digit:0.2,two_digit_no_carry:0.8",
    )
    assert len(examples) == 37
