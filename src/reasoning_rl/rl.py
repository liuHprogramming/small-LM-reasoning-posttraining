from __future__ import annotations

from dataclasses import dataclass

import torch
from torch.nn import functional as F

from reasoning_rl.eval import format_prompt, generate_completion
from reasoning_rl.model import TransformerLM
from reasoning_rl.reward import (
    RewardConfig,
    RewardResult,
    extract_addition_operands,
    score_math_completion,
)
from reasoning_rl.tokenizer import ByteTokenizer


@dataclass(frozen=True)
class PolicySample:
    prompt: str
    completion: str
    target: int
    reward: RewardResult


def sample_policy_completion(
    model: TransformerLM,
    tokenizer: ByteTokenizer,
    prompt: str,
    target: int,
    device: str,
    reward_config: RewardConfig,
    max_new_tokens: int,
    temperature: float,
    top_k: int | None,
) -> PolicySample:
    completion = generate_completion(
        model=model,
        tokenizer=tokenizer,
        prompt=prompt,
        device=device,
        max_new_tokens=max_new_tokens,
        temperature=temperature,
        top_k=top_k,
    )
    reward = score_math_completion(
        completion,
        target,
        reward_config,
        expected_operands=extract_addition_operands(prompt),
    )
    return PolicySample(prompt=prompt, completion=completion, target=target, reward=reward)


def completion_logprob_mean(
    model: TransformerLM,
    tokenizer: ByteTokenizer,
    prompt: str,
    completion: str,
    device: str,
) -> torch.Tensor:
    prompt_ids = tokenizer.encode(prompt)
    completion_ids = tokenizer.encode(completion)
    full_ids = prompt_ids + completion_ids
    if len(full_ids) < 2:
        raise ValueError("prompt plus completion must contain at least two tokens")
    if len(full_ids) > model.config.context_length + 1:
        full_ids = full_ids[-(model.config.context_length + 1) :]
        prompt_ids = prompt_ids[-min(len(prompt_ids), len(full_ids)) :]

    input_ids = torch.tensor([full_ids[:-1]], dtype=torch.long, device=device)
    target_ids = torch.tensor([full_ids[1:]], dtype=torch.long, device=device)
    logits, _ = model(input_ids)
    token_logprobs = F.log_softmax(logits, dim=-1).gather(-1, target_ids.unsqueeze(-1)).squeeze(-1)

    completion_start = max(len(prompt_ids) - 1, 0)
    mask = torch.zeros_like(token_logprobs, dtype=torch.bool)
    mask[:, completion_start:] = True
    if not mask.any():
        raise ValueError("completion contains no tokens inside the context window")
    return token_logprobs[mask].mean()


def policy_gradient_loss(
    model: TransformerLM,
    tokenizer: ByteTokenizer,
    samples: list[PolicySample],
    baseline: float,
    device: str,
) -> torch.Tensor:
    losses = []
    for sample in samples:
        advantage = sample.reward.reward - baseline
        logprob = completion_logprob_mean(
            model=model,
            tokenizer=tokenizer,
            prompt=sample.prompt,
            completion=sample.completion,
            device=device,
        )
        losses.append(-advantage * logprob)

    if not losses:
        raise ValueError("policy_gradient_loss requires at least one sample")
    return torch.stack(losses).mean()


def kl_regularized_policy_gradient_loss(
    model: TransformerLM,
    reference_model: TransformerLM,
    tokenizer: ByteTokenizer,
    samples: list[PolicySample],
    baseline: float,
    kl_beta: float,
    device: str,
) -> tuple[torch.Tensor, torch.Tensor]:
    losses = []
    kl_terms = []
    for sample in samples:
        advantage = sample.reward.reward - baseline
        logprob = completion_logprob_mean(
            model=model,
            tokenizer=tokenizer,
            prompt=sample.prompt,
            completion=sample.completion,
            device=device,
        )
        with torch.no_grad():
            reference_logprob = completion_logprob_mean(
                model=reference_model,
                tokenizer=tokenizer,
                prompt=sample.prompt,
                completion=sample.completion,
                device=device,
            )
        kl_estimate = logprob - reference_logprob
        losses.append(-advantage * logprob + kl_beta * kl_estimate)
        kl_terms.append(kl_estimate.detach())

    if not losses:
        raise ValueError("kl_regularized_policy_gradient_loss requires at least one sample")
    return torch.stack(losses).mean(), torch.stack(kl_terms).mean()


def math_prompt_and_target(question: str, answer: int) -> tuple[str, int]:
    class _Example:
        def __init__(self, question: str, answer: int) -> None:
            self.question = question
            self.answer = answer

    return format_prompt(_Example(question, answer)), answer  # type: ignore[arg-type]
