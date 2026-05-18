import torch

from reasoning_rl.model import TransformerConfig, TransformerLM


def test_transformer_lm_forward_shape() -> None:
    config = TransformerConfig(
        vocab_size=256,
        context_length=16,
        d_model=32,
        n_layers=2,
        n_heads=4,
        d_ff=64,
    )
    model = TransformerLM(config)
    input_ids = torch.randint(0, config.vocab_size, (2, 16))
    logits, loss = model(input_ids, labels=input_ids)

    assert logits.shape == (2, 16, config.vocab_size)
    assert loss is not None
