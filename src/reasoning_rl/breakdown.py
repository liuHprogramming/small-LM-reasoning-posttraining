from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass
from pathlib import Path

from reasoning_rl.checkpoint import load_checkpoint
from reasoning_rl.config import load_experiment_config
from reasoning_rl.data import MathExample, make_math_examples
from reasoning_rl.eval import extract_answer, format_prompt, generate_completion

QUESTION_RE = re.compile(r"What is (\d+) \+ (\d+)\?")


@dataclass(frozen=True)
class ProblemFeatures:
    left: int
    right: int
    has_carry: bool
    has_two_digit_operand: bool
    sum_ge_100: bool


@dataclass(frozen=True)
class BucketMetrics:
    total: int
    correct: int
    accuracy: float
    mean_abs_error: float | None


@dataclass(frozen=True)
class BreakdownResult:
    total: int
    correct: int
    accuracy: float
    parse_failures: int
    buckets: dict[str, BucketMetrics]
    samples: list[dict[str, object]]


def parse_addition_question(question: str) -> ProblemFeatures:
    match = QUESTION_RE.fullmatch(question)
    if match is None:
        raise ValueError(f"unsupported question format: {question}")
    left = int(match.group(1))
    right = int(match.group(2))
    return ProblemFeatures(
        left=left,
        right=right,
        has_carry=left % 10 + right % 10 >= 10,
        has_two_digit_operand=left >= 10 or right >= 10,
        sum_ge_100=left + right >= 100,
    )


def bucket_names(example: MathExample) -> list[str]:
    features = parse_addition_question(example.question)
    names = ["all"]
    if not features.has_two_digit_operand:
        names.append("single_digit")
    elif features.has_carry:
        names.append("two_digit_with_carry")
    else:
        names.append("two_digit_no_carry")

    if features.sum_ge_100:
        names.append("sum_ge_100")
    else:
        names.append("sum_lt_100")
    return names


def _bucket_metrics(rows: list[dict[str, object]]) -> BucketMetrics:
    total = len(rows)
    correct = sum(bool(row["correct"]) for row in rows)
    abs_errors = [
        abs(int(row["predicted"]) - int(row["target"]))
        for row in rows
        if row["predicted"] is not None
    ]
    mean_abs_error = sum(abs_errors) / len(abs_errors) if abs_errors else None
    return BucketMetrics(
        total=total,
        correct=correct,
        accuracy=correct / total if total else 0.0,
        mean_abs_error=mean_abs_error,
    )


def evaluate_breakdown(
    checkpoint_path: Path,
    config_path: Path,
    out_path: Path,
    dataset: str | None = None,
    eval_examples: int | None = None,
    device: str | None = None,
    sample_limit: int = 30,
) -> BreakdownResult:
    config = load_experiment_config(config_path)
    eval_device = device or config.device
    examples = make_math_examples(
        dataset=dataset or config.dataset,
        n=eval_examples or config.eval_examples,
        max_value=config.max_value,
        seed=config.seed + 1,
        curriculum_mix=None,
    )
    model, tokenizer = load_checkpoint(checkpoint_path, eval_device)

    rows: list[dict[str, object]] = []
    grouped: dict[str, list[dict[str, object]]] = {}
    parse_failures = 0
    for example in examples:
        completion = generate_completion(
            model=model,
            tokenizer=tokenizer,
            prompt=format_prompt(example),
            device=eval_device,
            max_new_tokens=80,
            temperature=0.0,
            top_k=None,
        )
        predicted = extract_answer(completion)
        correct = predicted == example.answer
        parse_failures += int(predicted is None)
        row = {
            "question": example.question,
            "target": example.answer,
            "predicted": predicted,
            "correct": correct,
            "completion": completion,
        }
        rows.append(row)
        for name in bucket_names(example):
            grouped.setdefault(name, []).append(row)

    result = BreakdownResult(
        total=len(rows),
        correct=sum(bool(row["correct"]) for row in rows),
        accuracy=sum(bool(row["correct"]) for row in rows) / len(rows) if rows else 0.0,
        parse_failures=parse_failures,
        buckets={name: _bucket_metrics(items) for name, items in sorted(grouped.items())},
        samples=[row for row in rows if not row["correct"]][:sample_limit],
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(asdict(result), indent=2) + "\n")
    return result
