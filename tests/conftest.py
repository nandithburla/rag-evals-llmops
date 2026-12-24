from collections.abc import Callable
from pathlib import Path

import pytest

from rag_evals.chunking import chunk_knowledge_base
from rag_evals.embeddings import HashingEmbedder
from rag_evals.llm import LLMResponse
from rag_evals.retrieval import Retriever

ROOT = Path(__file__).resolve().parents[1]
KB_DIR = ROOT / "knowledge_base"
GOLDEN_SET = ROOT / "evals" / "golden_set.jsonl"


class FakeLLM:
    """Answers with whatever the responder function returns; records every call."""

    def __init__(self, responder: Callable[[list[dict], bool], str], model: str = "fake-model"):
        self.model = model
        self.responder = responder
        self.calls: list[list[dict]] = []

    def complete(self, messages, *, json_mode=False, model=None) -> LLMResponse:
        self.calls.append(messages)
        text = self.responder(messages, json_mode)
        return LLMResponse(
            text=text, prompt_tokens=100, completion_tokens=20, latency_ms=5.0, model=self.model
        )


@pytest.fixture(scope="session")
def retriever() -> Retriever:
    return Retriever(chunk_knowledge_base(KB_DIR), HashingEmbedder())
