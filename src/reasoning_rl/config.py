from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path

from reasoning_rl.model import TransformerConfig


@dataclass(frozen=True)
class ExperimentConfig:
    seed: int = 0
    train_examples: int = 10_000
    eval_examples: int = 200
    max_value: int = 99
    dataset: str = "addition"
    curriculum_mix: str | None = None
    batch_size: int = 16
    steps: int = 500
    lr: float = 3e-4
    weight_decay: float = 0.1
    grad_clip: float = 1.0
    device: str = "cpu"
    model: TransformerConfig | None = None

    def resolved_model(self) -> TransformerConfig:
        if self.model is not None:
            return self.model
        return TransformerConfig(vocab_size=256)


def save_experiment_config(config: ExperimentConfig, path: Path) -> None:
    data = asdict(config)
    if config.model is None:
        data["model"] = asdict(config.resolved_model())
    path.write_text(json.dumps(data, indent=2) + "\n")


def load_experiment_config(path: Path) -> ExperimentConfig:
    data = json.loads(path.read_text())
    model_data = data.pop("model")
    return ExperimentConfig(model=TransformerConfig(**model_data), **data)
