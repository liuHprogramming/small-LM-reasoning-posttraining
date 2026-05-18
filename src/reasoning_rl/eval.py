from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass
from pathlib import Path

import torch

from reasoning_rl.checkpoint import load_checkpoint
from reasoning_rl.config import load_experiment_config
from reasoning_rl.data import MathExample, make_math_examples
from reasoning_rl.model import TransformerLM
from reasoning_rl.tokenizer import ByteTokenizer

ANSWER_RE = re.compile(r"Answer:\s*(-?\d+)")
ANSWER_LINE_RE = re.compile(r"Answer:\s*-?\d+")
FALLBACK_INT_RE = re.compile(r"-?\d+")


@dataclass(frozen=True)
class EvalResult:
    accuracy: float
    correct: int
    total: int
    parse_failures: int
    samples: list[dict[str, object]]


def format_prompt(example: MathExample) -> str:
    return f"Question: {example.question}\nReasoning:"


def extract_answer(text: str) -> int | None:
    answer_match = ANSWER_RE.search(text)
    if answer_match is not None:
        return int(answer_match.group(1))

    numbers = FALLBACK_INT_RE.findall(text)
    if not numbers:
        return None
    return int(numbers[-1])


def truncate_after_first_answer(text: str) -> str:
    answer_line_match = ANSWER_LINE_RE.search(text)
    if answer_line_match is None:
        return text
    return text[: answer_line_match.end()] + "\n"


@torch.no_grad()
def generate_completion(
    model: TransformerLM,
    tokenizer: ByteTokenizer,
    prompt: str,
    device: str,
    max_new_tokens: int,
    temperature: float,
    top_k: int | None,
) -> str:
    model.eval()
    input_ids = torch.tensor([tokenizer.encode(prompt)], dtype=torch.long, device=device)
    output_ids = model.generate(
        input_ids,
        max_new_tokens=max_new_tokens,
        temperature=temperature,
        top_k=top_k,
    )
    completion_ids = output_ids[0, input_ids.size(1) :].tolist()
    return truncate_after_first_answer(tokenizer.decode(completion_ids))


def evaluate_addition(
    model: TransformerLM,
    tokenizer: ByteTokenizer,
    examples: list[MathExample],
    device: str,
    max_new_tokens: int = 80,
    temperature: float = 0.0,
    top_k: int | None = None,
    sample_limit: int = 20,
) -> EvalResult:
    correct = 0
    parse_failures = 0
    samples: list[dict[str, object]] = []

    for example in examples:
        prompt = format_prompt(example)
        completion = generate_completion(
            model=model,
            tokenizer=tokenizer,
            prompt=prompt,
            device=device,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_k=top_k,
        )
        predicted = extract_answer(completion)
        is_correct = predicted == example.answer
        correct += int(is_correct)
        parse_failures += int(predicted is None)

        if len(samples) < sample_limit:
            samples.append(
                {
                    "question": example.question,
                    "target": example.answer,
                    "predicted": predicted,
                    "correct": is_correct,
                    "completion": completion,
                }
            )

    total = len(examples)
    return EvalResult(
        accuracy=correct / total if total else 0.0,
        correct=correct,
        total=total,
        parse_failures=parse_failures,
        samples=samples,
    )


def evaluate_checkpoint(
    checkpoint_path: Path,
    config_path: Path,
    out_path: Path,
    dataset: str | None = None,
    eval_examples: int | None = None,
    device: str | None = None,
) -> EvalResult:
    experiment_config = load_experiment_config(config_path)
    eval_device = device or experiment_config.device
    examples = make_math_examples(
        dataset=dataset or experiment_config.dataset,
        n=eval_examples or experiment_config.eval_examples,
        max_value=experiment_config.max_value,
        seed=experiment_config.seed + 1,
        curriculum_mix=None,
    )
    model, tokenizer = load_checkpoint(checkpoint_path, eval_device)
    result = evaluate_addition(model, tokenizer, examples, device=eval_device)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(asdict(result), indent=2) + "\n")
    return result
