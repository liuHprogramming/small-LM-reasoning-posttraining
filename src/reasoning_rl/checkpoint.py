from __future__ import annotations

from dataclasses import asdict
from pathlib import Path

import torch

from reasoning_rl.model import TransformerConfig, TransformerLM
from reasoning_rl.tokenizer import ByteTokenizer


def save_checkpoint(model: TransformerLM, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model": model.state_dict(),
            "config": asdict(model.config),
        },
        path,
    )


def load_checkpoint(checkpoint_path: Path, device: str) -> tuple[TransformerLM, ByteTokenizer]:
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=True)
    config = TransformerConfig(**checkpoint["config"])
    model = TransformerLM(config).to(device)
    model.load_state_dict(checkpoint["model"])
    return model, ByteTokenizer()
