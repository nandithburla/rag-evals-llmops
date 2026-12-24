"""Text embeddings: text -> vector of numbers, where similar meaning = nearby vectors."""

from __future__ import annotations

import hashlib
import re
from pathlib import Path
from typing import Protocol

import numpy as np


class Embedder(Protocol):
    name: str

    def embed_documents(self, texts: list[str]) -> np.ndarray: ...

    def embed_query(self, text: str) -> np.ndarray: ...


def _normalize(matrix: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(matrix, axis=-1, keepdims=True)
    return (matrix / np.where(norms == 0, 1, norms)).astype(np.float32)


class FastEmbedEmbedder:
    """Local ONNX embedding model (default: BAAI/bge-small-en-v1.5, 384 dimensions).
    Runs on CPU with no API key; the model (~67 MB) is downloaded once on first use."""

    def __init__(self, model_name: str, cache_dir: Path | None = None):
        from fastembed import TextEmbedding  # heavy import, only when actually used

        self.name = model_name
        self._model = TextEmbedding(model_name, cache_dir=str(cache_dir) if cache_dir else None)

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        return _normalize(np.array(list(self._model.passage_embed(texts))))

    def embed_query(self, text: str) -> np.ndarray:
        # query_embed adds the model's query instruction (bge models expect one)
        return _normalize(np.array(list(self._model.query_embed(text))))[0]


class HashingEmbedder:
    """Deterministic bag-of-words embedder for tests: no download, no randomness."""

    def __init__(self, dim: int = 512):
        self.name = f"hashing-{dim}"
        self.dim = dim

    def _vector(self, text: str) -> np.ndarray:
        vec = np.zeros(self.dim, dtype=np.float32)
        for token in re.findall(r"[a-z0-9]+", text.lower()):
            digest = hashlib.md5(token.encode()).digest()
            vec[int.from_bytes(digest[:4], "little") % self.dim] += 1.0
        return vec

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        return _normalize(np.stack([self._vector(t) for t in texts]))

    def embed_query(self, text: str) -> np.ndarray:
        return _normalize(self._vector(text)[None, :])[0]
