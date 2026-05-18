from __future__ import annotations

import re
from dataclasses import dataclass

from reasoning_rl.eval import extract_answer

ADDITION_RE = re.compile(r"(\d+)\s*\+\s*(\d+)")


@dataclass(frozen=True)
class RewardConfig:
    correct_reward: float = 1.0
    parse_reward: float = 0.05
    incorrect_reward: float = 0.0
    max_length: int = 120
    length_penalty: float = 0.0
    operand_copy_penalty: float = 0.0


@dataclass(frozen=True)
class RewardResult:
    reward: float
    predicted: int | None
    is_correct: bool
    is_parseable: bool
    operands_consistent: bool | None = None


def extract_addition_operands(text: str) -> tuple[int, int] | None:
    match = ADDITION_RE.search(text)
    if match is None:
        return None
    return int(match.group(1)), int(match.group(2))


def operands_match(
    completion: str,
    expected_operands: tuple[int, int] | None,
) -> bool | None:
    if expected_operands is None:
        return None
    observed = extract_addition_operands(completion)
    if observed is None:
        return False
    return observed == expected_operands


def score_math_completion(
    completion: str,
    target: int,
    config: RewardConfig,
    expected_operands: tuple[int, int] | None = None,
) -> RewardResult:
    predicted = extract_answer(completion)
    is_parseable = predicted is not None
    is_correct = predicted == target
    operands_consistent = operands_match(completion, expected_operands)

    if is_correct:
        reward = config.correct_reward
    elif is_parseable:
        reward = config.parse_reward
    else:
        reward = config.incorrect_reward

    extra_chars = max(len(completion) - config.max_length, 0)
    reward -= config.length_penalty * extra_chars
    if operands_consistent is False:
        reward -= config.operand_copy_penalty
    return RewardResult(
        reward=reward,
        predicted=predicted,
        is_correct=is_correct,
        is_parseable=is_parseable,
        operands_consistent=operands_consistent,
    )
