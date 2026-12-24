"""Retrieval: find the chunks most likely to contain the answer.

Three modes, so their quality can be compared with the eval suite:
  * vector : cosine similarity of embeddings (good at meaning: "money back" ~ "refund")
  * bm25   : keyword ranking (good at exact terms: "₹300", "PNR", "Gold")
  * hybrid : both rankings merged with Reciprocal Rank Fusion (RRF)
"""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
from rank_bm25 import BM25Okapi

from rag_evals.chunking import Chunk, chunk_knowledge_base
from rag_evals.embeddings import Embedder

STOPWORDS = frozenset(
    {
        "a",
        "an",
        "and",
        "are",
        "at",
        "be",
        "by",
        "can",
        "do",
        "does",
        "for",
        "from",
        "how",
        "i",
        "if",
        "in",
        "is",
        "it",
        "my",
        "of",
        "on",
        "or",
        "the",
        "to",
        "what",
        "when",
        "where",
        "which",
        "who",
        "will",
        "with",
        "you",
        "your",
    }
)
RRF_K = 60  # standard constant from the RRF paper; dampens the weight of top ranks


def stem(token: str) -> str:
    """Light plural folding so 'bicycles' matches 'bicycle' and 'years' matches 'year'.
    Deliberately simple: aggressive stemmers merge unrelated words in short policy texts."""
    if len(token) > 4 and token.endswith("ies"):
        return token[:-3] + "y"
    if len(token) > 3 and token.endswith("s") and not token.endswith(("ss", "us", "is")):
        return token[:-1]
    return token


def tokenize(text: str) -> list[str]:
    return [stem(t) for t in re.findall(r"[a-z0-9]+", text.lower()) if t not in STOPWORDS]


def reciprocal_rank_fusion(rankings: Sequence[Sequence[int]], k: int = RRF_K) -> list[int]:
    """Merge several rankings: each item scores sum(1 / (k + rank)) over the rankings."""
    scores: dict[int, float] = {}
    for ranking in rankings:
        for rank, index in enumerate(ranking, start=1):
            scores[index] = scores.get(index, 0.0) + 1.0 / (k + rank)
    return sorted(scores, key=lambda i: scores[i], reverse=True)


@dataclass(frozen=True)
class Retrieved:
    chunk: Chunk
    rank: int


class Retriever:
    def __init__(
        self, chunks: list[Chunk], embedder: Embedder, embeddings: np.ndarray | None = None
    ):
        if not chunks:
            raise ValueError("No chunks to index: is the knowledge base folder empty?")
        self.chunks = chunks
        self.embedder = embedder
        self.embeddings = (
            embeddings
            if embeddings is not None
            else embedder.embed_documents([c.render() for c in chunks])
        )
        self._bm25 = BM25Okapi([tokenize(c.render()) for c in chunks])

    def vector_ranking(self, query: str) -> list[int]:
        scores = self.embeddings @ self.embedder.embed_query(query)
        return [int(i) for i in np.argsort(-scores)]

    def bm25_ranking(self, query: str) -> list[int]:
        """Only chunks that share at least one keyword with the query. Ranking the rest
        would be arbitrary, and in hybrid mode that noise outvotes good vector results."""
        scores = self._bm25.get_scores(tokenize(query))
        order = np.argsort(-scores, kind="stable")
        return [int(i) for i in order if scores[i] > 0]

    def search(self, query: str, k: int = 4, mode: str = "hybrid") -> list[Retrieved]:
        if mode == "vector":
            ranking = self.vector_ranking(query)
        elif mode == "bm25":
            ranking = self.bm25_ranking(query)
        elif mode == "hybrid":
            ranking = reciprocal_rank_fusion([self.vector_ranking(query), self.bm25_ranking(query)])
        else:
            raise ValueError(f"Unknown retrieval mode {mode!r}")
        return [Retrieved(self.chunks[i], rank) for rank, i in enumerate(ranking[:k], start=1)]


# ----------------------------------------------------------------------------- cached index


def _fingerprint(kb_dir: Path, embedder_name: str) -> str:
    digest = hashlib.sha256(embedder_name.encode())
    for path in sorted(Path(kb_dir).glob("*.md")):
        digest.update(path.name.encode())
        digest.update(path.read_bytes())
    return digest.hexdigest()[:16]


def load_retriever(kb_dir: Path, embedder: Embedder, cache_dir: Path) -> Retriever:
    """Build the index, or reuse the cached one if the documents and model are unchanged."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache = cache_dir / f"index-{_fingerprint(kb_dir, embedder.name)}.npz"
    if cache.exists():
        data = np.load(cache, allow_pickle=False)
        chunks = [Chunk(**c) for c in json.loads(str(data["chunks"]))]
        return Retriever(chunks, embedder, embeddings=data["embeddings"])

    chunks = chunk_knowledge_base(kb_dir)
    retriever = Retriever(chunks, embedder)
    for old in cache_dir.glob("index-*.npz"):
        old.unlink()
    np.savez(
        cache,
        embeddings=retriever.embeddings,
        chunks=np.array(json.dumps([asdict(c) for c in chunks])),
    )
    return retriever
