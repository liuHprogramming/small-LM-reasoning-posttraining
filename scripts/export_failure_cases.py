from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path

from reasoning_rl.checkpoint import load_checkpoint
from reasoning_rl.config import load_experiment_config
from reasoning_rl.data import MathExample
from reasoning_rl.eval import extract_answer, format_prompt, generate_completion


@dataclass(frozen=True)
class AdditionCase:
    left: int
    right: int
    category: str

    @property
    def question(self) -> str:
        return f"What is {self.left} + {self.right}?"

    @property
    def answer(self) -> int:
        return self.left + self.right

    def as_example(self) -> MathExample:
        return MathExample(
            question=self.question,
            reasoning=f"{self.left} + {self.right} = {self.answer}.",
            answer=self.answer,
        )


@dataclass(frozen=True)
class CheckpointSpec:
    name: str
    checkpoint: Path
    config: Path


@dataclass(frozen=True)
class CasePrediction:
    model: str
    predicted: int | None
    correct: bool
    completion: str


@dataclass(frozen=True)
class CaseComparison:
    question: str
    target: int
    category: str
    predictions: list[CasePrediction]


DEFAULT_CASES = [
    AdditionCase(97, 8, "mixed digit, carry, sum >= 100"),
    AdditionCase(62, 3, "mixed digit, no carry, sum < 100"),
    AdditionCase(3, 83, "mixed digit, no carry, sum < 100"),
    AdditionCase(2, 53, "mixed digit, no carry, sum < 100"),
    AdditionCase(7, 61, "mixed digit, no carry, sum < 100"),
    AdditionCase(3, 29, "mixed digit, carry, sum < 100"),
    AdditionCase(4, 86, "mixed digit, carry, sum < 100"),
    AdditionCase(9, 10, "mixed digit, no carry, sum < 100"),
    AdditionCase(37, 8, "mixed digit, carry, sum < 100"),
    AdditionCase(83, 48, "two digit, carry, sum >= 100"),
    AdditionCase(47, 62, "two digit, no carry, sum >= 100"),
    AdditionCase(65, 44, "two digit, no carry, sum >= 100"),
]


DEFAULT_CHECKPOINTS = [
    CheckpointSpec(
        "Old curriculum continuation",
        Path("runs/sft_control_old_mix_continuation/sft_model.pt"),
        Path("runs/sft_control_old_mix_continuation/config.json"),
    ),
    CheckpointSpec(
        "Targeted mixed-digit SFT",
        Path("runs/sft_targeted_mixed_digit/sft_model.pt"),
        Path("runs/sft_targeted_mixed_digit/config.json"),
    ),
    CheckpointSpec(
        "KL-RL polish beta=0.05",
        Path("runs/rl_targeted_kl_polish_100_b005/rl_model.pt"),
        Path("runs/rl_targeted_kl_polish_100_b005/config.json"),
    ),
    CheckpointSpec(
        "KL-RL + copy penalty",
        Path("runs/rl_targeted_kl_copy_penalty_100_b005_p020/rl_model.pt"),
        Path("runs/rl_targeted_kl_copy_penalty_100_b005_p020/config.json"),
    ),
]


def evaluate_cases(
    cases: list[AdditionCase],
    checkpoints: list[CheckpointSpec],
    *,
    device: str | None = None,
) -> list[CaseComparison]:
    comparisons = [
        CaseComparison(
            question=case.question,
            target=case.answer,
            category=case.category,
            predictions=[],
        )
        for case in cases
    ]

    for spec in checkpoints:
        config = load_experiment_config(spec.config)
        eval_device = device or config.device
        model, tokenizer = load_checkpoint(spec.checkpoint, eval_device)
        for index, case in enumerate(cases):
            example = case.as_example()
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
            prediction = CasePrediction(
                model=spec.name,
                predicted=predicted,
                correct=predicted == case.answer,
                completion=completion,
            )
            comparisons[index].predictions.append(prediction)

    return comparisons


def model_accuracy(comparisons: list[CaseComparison]) -> dict[str, tuple[int, int]]:
    counts: dict[str, list[int]] = {}
    for comparison in comparisons:
        for prediction in comparison.predictions:
            correct, total = counts.setdefault(prediction.model, [0, 0])
            counts[prediction.model] = [correct + int(prediction.correct), total + 1]
    return {model: (values[0], values[1]) for model, values in counts.items()}


def clean_completion(text: str) -> str:
    return text.strip().replace("\n", "<br>")


def prediction_label(prediction: CasePrediction) -> str:
    mark = "correct" if prediction.correct else "wrong"
    value = "parse fail" if prediction.predicted is None else str(prediction.predicted)
    return f"{value} ({mark})"


def format_summary_table(comparisons: list[CaseComparison]) -> str:
    model_names = [prediction.model for prediction in comparisons[0].predictions]
    lines = [
        "| Case | Target | Category | " + " | ".join(model_names) + " |",
        "|---|---:|---|" + "---:|" * len(model_names),
    ]
    for comparison in comparisons:
        lines.append(
            "| "
            + " | ".join(
                [
                    comparison.question,
                    str(comparison.target),
                    comparison.category,
                    *[prediction_label(prediction) for prediction in comparison.predictions],
                ]
            )
            + " |"
        )
    return "\n".join(lines)


def format_accuracy_table(comparisons: list[CaseComparison]) -> str:
    lines = ["| Model | Selected-Case Accuracy |", "|---|---:|"]
    for model, (correct, total) in model_accuracy(comparisons).items():
        lines.append(f"| {model} | {correct}/{total} ({100 * correct / total:.1f}%) |")
    return "\n".join(lines)


def format_completion_details(comparisons: list[CaseComparison], limit: int) -> str:
    blocks = []
    for comparison in comparisons[:limit]:
        lines = [
            f"### {comparison.question}",
            "",
            f"Target: `{comparison.target}`. Category: {comparison.category}.",
            "",
        ]
        for prediction in comparison.predictions:
            lines.extend(
                [
                    f"- {prediction.model}: `{prediction_label(prediction)}`",
                    f"  - Completion: {clean_completion(prediction.completion)}",
                ]
            )
        blocks.append("\n".join(lines))
    return "\n\n".join(blocks)


def format_report(comparisons: list[CaseComparison], detail_limit: int = 8) -> str:
    return (
        "# Qualitative Failure Case Export\n\n"
        "These examples were selected from the old-curriculum continuation's "
        "held-out failures. They emphasize the discovered mixed-digit weakness "
        "and compare how later checkpoints answer the same prompts. This is a "
        "stress test, not a representative accuracy estimate.\n\n"
        "## Selected-Case Accuracy\n\n"
        f"{format_accuracy_table(comparisons)}\n\n"
        "The targeted curriculum fixes several format-corruption failures from "
        "the old continuation, but the remaining misses show a persistent digit "
        "substitution weakness such as turning `3 + 83` into `3 + 83 = 96` or "
        "`2 + 53` into `2 + 63 = 65`. This gives the project a concrete next "
        "research target instead of only a final score.\n\n"
        "## Prediction Matrix\n\n"
        f"{format_summary_table(comparisons)}\n\n"
        "## Completion Details\n\n"
        f"{format_completion_details(comparisons, detail_limit)}\n"
    )


def write_outputs(comparisons: list[CaseComparison], out_dir: Path) -> tuple[Path, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / "failure_cases.json"
    md_path = out_dir / "failure_cases.md"
    json_path.write_text(json.dumps([asdict(item) for item in comparisons], indent=2) + "\n")
    md_path.write_text(format_report(comparisons))
    return json_path, md_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", type=Path, default=Path("reports"))
    parser.add_argument("--device", type=str, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    comparisons = evaluate_cases(DEFAULT_CASES, DEFAULT_CHECKPOINTS, device=args.device)
    json_path, md_path = write_outputs(comparisons, args.out_dir)
    print(f"wrote {json_path}")
    print(f"wrote {md_path}")


if __name__ == "__main__":
    main()
