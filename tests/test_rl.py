import torch

from reasoning_rl.model import TransformerConfig, TransformerLM
from reasoning_rl.rl import (
    completion_logprob_mean,
    kl_regularized_policy_gradient_loss,
    policy_gradient_loss,
)
from reasoning_rl.reward import RewardConfig, score_math_completion
from reasoning_rl.tokenizer import ByteTokenizer


def test_completion_logprob_mean_returns_scalar() -> None:
    tokenizer = ByteTokenizer()
    model = TransformerLM(
        TransformerConfig(
            vocab_size=256,
            context_length=32,
            d_model=32,
            n_layers=1,
            n_heads=4,
            d_ff=64,
        )
    )
    value = completion_logprob_mean(model, tokenizer, "Question: 1 + 1\nReasoning:", " 1 + 1 = 2.\nAnswer: 2\n", "cpu")
    assert value.shape == torch.Size([])


def test_policy_gradient_loss_returns_scalar() -> None:
    tokenizer = ByteTokenizer()
    model = TransformerLM(
        TransformerConfig(
            vocab_size=256,
            context_length=64,
            d_model=32,
            n_layers=1,
            n_heads=4,
            d_ff=64,
        )
    )
    reward = score_math_completion(" 1 + 1 = 2.\nAnswer: 2\n", 2, RewardConfig())
    sample = type(
        "Sample",
        (),
        {
            "prompt": "Question: 1 + 1\nReasoning:",
            "completion": " 1 + 1 = 2.\nAnswer: 2\n",
            "reward": reward,
        },
    )()
    loss = policy_gradient_loss(model, tokenizer, [sample], baseline=0.05, device="cpu")
    assert loss.shape == torch.Size([])


def test_kl_regularized_policy_gradient_loss_returns_scalar_and_kl() -> None:
    tokenizer = ByteTokenizer()
    config = TransformerConfig(
        vocab_size=256,
        context_length=64,
        d_model=32,
        n_layers=1,
        n_heads=4,
        d_ff=64,
    )
    model = TransformerLM(config)
    reference_model = TransformerLM(config)
    reference_model.load_state_dict(model.state_dict())
    reward = score_math_completion(" 1 + 1 = 2.\nAnswer: 2\n", 2, RewardConfig())
    sample = type(
        "Sample",
        (),
        {
            "prompt": "Question: 1 + 1\nReasoning:",
            "completion": " 1 + 1 = 2.\nAnswer: 2\n",
            "reward": reward,
        },
    )()

    loss, mean_kl = kl_regularized_policy_gradient_loss(
        model=model,
        reference_model=reference_model,
        tokenizer=tokenizer,
        samples=[sample],
        baseline=0.05,
        kl_beta=0.1,
        device="cpu",
    )

    assert loss.shape == torch.Size([])
    assert mean_kl.shape == torch.Size([])
