from reasoning_rl.eval import extract_answer, truncate_after_first_answer


def test_extract_answer_prefers_answer_field() -> None:
    assert extract_answer("Reasoning: 2 + 3 = 5.\nAnswer: 5") == 5


def test_extract_answer_falls_back_to_last_integer() -> None:
    assert extract_answer("2 + 3 = 5.") == 5


def test_extract_answer_returns_none_without_integer() -> None:
    assert extract_answer("I do not know.") is None


def test_truncate_after_first_answer_line() -> None:
    completion = " 2 + 3 = 5.\nAnswer: 5\n\nQuestion: What is 1 + 1?"
    assert truncate_after_first_answer(completion) == " 2 + 3 = 5.\nAnswer: 5\n"


def test_truncate_without_answer_keeps_text() -> None:
    completion = " 2 + 3 = 5."
    assert truncate_after_first_answer(completion) == completion
