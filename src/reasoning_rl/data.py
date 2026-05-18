from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Literal

import torch
from torch.utils.data import Dataset

from reasoning_rl.tokenizer import ByteTokenizer

AdditionDatasetName = Literal[
    "addition",
    "single_digit",
    "one_digit_plus_two_digit_no_carry",
    "one_digit_plus_two_digit_with_carry",
    "two_digit_no_carry",
    "two_digit_with_carry",
    "mixed_curriculum",
]


def parse_curriculum_mix(mix: str) -> list[tuple[AdditionDatasetName, float]]:
    parts = []
    for raw_part in mix.split(","):
        name, raw_weight = raw_part.split(":", maxsplit=1)
        weight = float(raw_weight)
        if weight <= 0:
            raise ValueError("curriculum weights must be positive")
        parts.append((name.strip(), weight))  # type: ignore[arg-type]

    total = sum(weight for _, weight in parts)
    if total <= 0:
        raise ValueError("curriculum mix must contain at least one positive weight")
    return [(name, weight / total) for name, weight in parts]


@dataclass(frozen=True)
class MathExample:
    question: str
    reasoning: str
    answer: int

    def as_text(self) -> str:
        return (
            f"Question: {self.question}\n"
            f"Reasoning: {self.reasoning}\n"
            f"Answer: {self.answer}\n"
        )


def make_addition_examples(n: int, max_value: int, seed: int) -> list[MathExample]:
    rng = random.Random(seed)
    examples = []
    for _ in range(n):
        a = rng.randint(0, max_value)
        b = rng.randint(0, max_value)
        examples.append(
            MathExample(
                question=f"What is {a} + {b}?",
                reasoning=f"{a} + {b} = {a + b}.",
                answer=a + b,
            )
        )
    return examples


def _has_ones_carry(a: int, b: int) -> bool:
    return a % 10 + b % 10 >= 10


def _make_filtered_addition_examples(
    n: int,
    seed: int,
    low: int,
    high: int,
    require_carry: bool | None,
) -> list[MathExample]:
    rng = random.Random(seed)
    examples = []
    attempts = 0
    max_attempts = n * 100
    while len(examples) < n and attempts < max_attempts:
        attempts += 1
        a = rng.randint(low, high)
        b = rng.randint(low, high)
        has_carry = _has_ones_carry(a, b)
        if require_carry is not None and has_carry != require_carry:
            continue
        examples.append(
            MathExample(
                question=f"What is {a} + {b}?",
                reasoning=f"{a} + {b} = {a + b}.",
                answer=a + b,
            )
        )

    if len(examples) < n:
        raise ValueError("could not generate enough filtered addition examples")
    return examples


def _make_mixed_digit_addition_examples(
    n: int,
    seed: int,
    max_value: int,
    require_carry: bool,
) -> list[MathExample]:
    rng = random.Random(seed)
    examples = []
    attempts = 0
    max_attempts = n * 100
    high = max(max_value, 10)
    while len(examples) < n and attempts < max_attempts:
        attempts += 1
        one_digit = rng.randint(0, 9)
        two_digit = rng.randint(10, high)
        a, b = (one_digit, two_digit) if rng.random() < 0.5 else (two_digit, one_digit)
        if _has_ones_carry(a, b) != require_carry:
            continue
        examples.append(
            MathExample(
                question=f"What is {a} + {b}?",
                reasoning=f"{a} + {b} = {a + b}.",
                answer=a + b,
            )
        )

    if len(examples) < n:
        raise ValueError("could not generate enough mixed-digit addition examples")
    return examples


def make_math_examples(
    dataset: AdditionDatasetName,
    n: int,
    max_value: int,
    seed: int,
    curriculum_mix: str | None = None,
) -> list[MathExample]:
    if curriculum_mix is not None:
        examples: list[MathExample] = []
        normalized = parse_curriculum_mix(curriculum_mix)
        counts = []
        used = 0
        for index, (bucket, weight) in enumerate(normalized):
            if index == len(normalized) - 1:
                bucket_n = n - used
            else:
                bucket_n = int(round(n * weight))
                used += bucket_n
            counts.append((bucket, bucket_n))

        for offset, (bucket, bucket_n) in enumerate(counts):
            examples.extend(
                make_math_examples(
                    dataset=bucket,
                    n=bucket_n,
                    max_value=max_value,
                    seed=seed + offset,
                    curriculum_mix=None,
                )
            )
        random.Random(seed).shuffle(examples)
        return examples

    if dataset == "addition":
        return make_addition_examples(n=n, max_value=max_value, seed=seed)
    if dataset == "single_digit":
        return make_addition_examples(n=n, max_value=9, seed=seed)
    if dataset == "one_digit_plus_two_digit_no_carry":
        return _make_mixed_digit_addition_examples(
            n=n,
            seed=seed,
            max_value=max_value,
            require_carry=False,
        )
    if dataset == "one_digit_plus_two_digit_with_carry":
        return _make_mixed_digit_addition_examples(
            n=n,
            seed=seed,
            max_value=max_value,
            require_carry=True,
        )
    if dataset == "two_digit_no_carry":
        return _make_filtered_addition_examples(
            n=n,
            seed=seed,
            low=10,
            high=max(max_value, 10),
            require_carry=False,
        )
    if dataset == "two_digit_with_carry":
        return _make_filtered_addition_examples(
            n=n,
            seed=seed,
            low=10,
            high=max(max_value, 10),
            require_carry=True,
        )
    if dataset == "mixed_curriculum":
        buckets = [
            ("single_digit", n // 5),
            ("one_digit_plus_two_digit_no_carry", n // 5),
            ("one_digit_plus_two_digit_with_carry", n // 5),
            ("two_digit_no_carry", n // 5),
            ("two_digit_with_carry", n - 4 * (n // 5)),
        ]
        examples: list[MathExample] = []
        for offset, (bucket, bucket_n) in enumerate(buckets):
            examples.extend(
                make_math_examples(
                    dataset=bucket,  # type: ignore[arg-type]
                    n=bucket_n,
                    max_value=max_value,
                    seed=seed + offset,
                    curriculum_mix=None,
                )
            )
        random.Random(seed).shuffle(examples)
        return examples
    raise ValueError(f"unknown math dataset: {dataset}")


class CausalTextDataset(Dataset[tuple[torch.Tensor, torch.Tensor]]):
    def __init__(self, text: str, tokenizer: ByteTokenizer, context_length: int) -> None:
        ids = tokenizer.encode(text)
        if len(ids) <= context_length:
            raise ValueError("text must contain more tokens than context_length")
        self.tokens = torch.tensor(ids, dtype=torch.long)
        self.context_length = context_length

    def __len__(self) -> int:
        return len(self.tokens) - self.context_length

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        chunk = self.tokens[idx : idx + self.context_length + 1]
        return chunk[:-1], chunk[1:]


class SupervisedMathDataset(Dataset[tuple[torch.Tensor, torch.Tensor]]):
    def __init__(
        self,
        examples: list[MathExample],
        tokenizer: ByteTokenizer,
        context_length: int,
        include_reasoning: bool = True,
    ) -> None:
        self.examples = examples
        self.tokenizer = tokenizer
        self.context_length = context_length
        self.include_reasoning = include_reasoning

    def __len__(self) -> int:
        return len(self.examples)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        example = self.examples[idx]
        prompt = f"Question: {example.question}\nReasoning:"
        if self.include_reasoning:
            completion = f" {example.reasoning}\nAnswer: {example.answer}\n"
        else:
            completion = f"\nAnswer: {example.answer}\n"

        prompt_ids = self.tokenizer.encode(prompt)
        completion_ids = self.tokenizer.encode(completion)
        ids = prompt_ids + completion_ids
        if len(ids) > self.context_length + 1:
            ids = ids[: self.context_length + 1]

        input_ids = ids[:-1]
        target_ids = ids[1:]
        labels = [-100] * len(target_ids)
        completion_start = max(len(prompt_ids) - 1, 0)
        labels[completion_start:] = target_ids[completion_start:]

        pad_len = self.context_length - len(input_ids)
        if pad_len < 0:
            input_ids = input_ids[: self.context_length]
            labels = labels[: self.context_length]
        else:
            input_ids = input_ids + [0] * pad_len
            labels = labels + [-100] * pad_len

        return torch.tensor(input_ids, dtype=torch.long), torch.tensor(labels, dtype=torch.long)
