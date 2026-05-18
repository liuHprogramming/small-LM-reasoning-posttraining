from __future__ import annotations


class ByteTokenizer:
    """Minimal byte-level tokenizer for early experiments."""

    vocab_size = 256

    def encode(self, text: str) -> list[int]:
        return list(text.encode("utf-8"))

    def decode(self, ids: list[int]) -> str:
        return bytes(ids).decode("utf-8", errors="replace")
