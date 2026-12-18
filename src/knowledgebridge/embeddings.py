"""Embedding model wrapper and token-aware chunking (notebook cells 31, 34).

``Embedder`` is a tiny interface so tests can inject a fake model without
downloading anything; ``SentenceTransformerEmbedder`` is the real one.
"""

from __future__ import annotations

from typing import Protocol, Sequence

import numpy as np


class Embedder(Protocol):
    max_seq_length: int

    def encode(self, texts: Sequence[str]) -> np.ndarray: ...  # normalised vectors, shape (n, d)

    def tokenize(self, text: str) -> list[int]: ...

    def detokenize(self, tokens: list[int]) -> str: ...

    def count_tokens(self, text: str) -> int: ...


class SentenceTransformerEmbedder:
    def __init__(self, model_name: str, device: str = "cpu"):
        from sentence_transformers import SentenceTransformer  # heavy import, keep lazy

        self.model = SentenceTransformer(model_name, device=device)
        self.tokenizer = self.model.tokenizer
        self.max_seq_length = self.model.max_seq_length

    def encode(self, texts: Sequence[str]) -> np.ndarray:
        return self.model.encode(list(texts), batch_size=32, normalize_embeddings=True, show_progress_bar=False)

    def tokenize(self, text: str) -> list[int]:
        return self.tokenizer.encode(text, add_special_tokens=False, truncation=False)

    def detokenize(self, tokens: list[int]) -> str:
        return self.tokenizer.decode(tokens, skip_special_tokens=True)

    def count_tokens(self, text: str) -> int:
        return len(self.tokenizer.encode(text, add_special_tokens=True))


def chunk_text(text: str, embedder: Embedder, chunk_size: int = 220, overlap: int = 40) -> list[str]:
    """Split text into overlapping windows of ``chunk_size`` tokens."""
    if not 0 <= overlap < chunk_size:
        raise ValueError("Invalid chunk overlap")
    if not isinstance(text, str) or not text.strip():
        return []

    tokens = embedder.tokenize(text)
    chunks, start = [], 0
    while start < len(tokens):
        end = min(start + chunk_size, len(tokens))
        chunks.append(embedder.detokenize(tokens[start:end]))
        if end == len(tokens):
            break
        start = end - overlap
    return chunks
