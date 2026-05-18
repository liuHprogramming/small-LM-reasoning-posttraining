from reasoning_rl.data import SupervisedMathDataset, make_addition_examples
from reasoning_rl.tokenizer import ByteTokenizer


def test_sft_dataset_masks_prompt_tokens() -> None:
    tokenizer = ByteTokenizer()
    dataset = SupervisedMathDataset(
        examples=make_addition_examples(n=1, max_value=3, seed=0),
        tokenizer=tokenizer,
        context_length=96,
        include_reasoning=True,
    )

    input_ids, labels = dataset[0]

    assert input_ids.shape == labels.shape
    assert (labels == -100).any()
    assert (labels != -100).any()
