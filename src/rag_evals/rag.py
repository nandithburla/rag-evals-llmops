"""The RAG pipeline: retrieve passages -> build the prompt -> generate -> check citations."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

from rag_evals.llm import LLMClient
from rag_evals.prompts import Prompt
from rag_evals.retrieval import Retrieved, Retriever
from rag_evals.tracing import Tracer

CITATION_RE = re.compile(r"\[(\d+)\]")

# Phrases that mean "the answer is not in the documents". v2 is told to use the first one;
# the others catch v1 (which has no such rule) and models that paraphrase.
ABSTAIN_PATTERNS = [
    r"don'?t have (that|this|any|the) information",
    r"do not have (that|this|any|the) information",
    r"(not|isn'?t) (mentioned|available|provided|included|specified|covered) in the",
    r"(context|passages?|knowledge base) (does|do) not (contain|mention|include|provide)",
    r"\bi (don'?t|do not) know\b",
    r"no information (about|on|regarding)",
]
_ABSTAIN_RE = re.compile("|".join(ABSTAIN_PATTERNS), re.IGNORECASE)


def is_abstention(text: str) -> bool:
    return bool(_ABSTAIN_RE.search(text))


def parse_citations(text: str, n_passages: int) -> tuple[list[int], list[int]]:
    """Citation numbers used in the answer: (valid ones, ones pointing at no passage)."""
    numbers = sorted({int(n) for n in CITATION_RE.findall(text)})
    valid = [n for n in numbers if 1 <= n <= n_passages]
    invalid = [n for n in numbers if n not in valid]
    return valid, invalid


def format_context(passages: list[Retrieved]) -> str:
    return "\n\n".join(
        f"[{i}] ({p.chunk.doc_title} > {p.chunk.section})\n{p.chunk.text}"
        for i, p in enumerate(passages, start=1)
    )


@dataclass
class Answer:
    question: str
    text: str
    passages: list[Retrieved]
    cited: list[int]
    invalid_citations: list[int]
    abstained: bool
    trace_id: str
    latency_ms: float
    prompt_tokens: int
    completion_tokens: int
    cost_usd: float
    metadata: dict[str, Any] = field(default_factory=dict)

    def sources(self) -> list[dict[str, Any]]:
        return [
            {
                "n": n,
                "doc_id": self.passages[n - 1].chunk.doc_id,
                "section": self.passages[n - 1].chunk.section,
            }
            for n in self.cited
        ]


class RAGPipeline:
    def __init__(
        self,
        retriever: Retriever,
        llm: LLMClient,
        prompt: Prompt,
        *,
        top_k: int = 4,
        mode: str = "hybrid",
        tracer: Tracer | None = None,
        price_input_per_1m: float = 0.0,
        price_output_per_1m: float = 0.0,
    ):
        self.retriever = retriever
        self.llm = llm
        self.prompt = prompt
        self.top_k = top_k
        self.mode = mode
        self.tracer = tracer or Tracer()
        self.prices = (price_input_per_1m, price_output_per_1m)

    def answer(self, question: str) -> Answer:
        trace = self.tracer.start(
            "rag.answer",
            input=question,
            prompt_version=self.prompt.version,
            retrieval_mode=self.mode,
            model=self.llm.model,
        )
        with trace.span("retrieve", mode=self.mode, k=self.top_k) as attrs:
            passages = self.retriever.search(question, k=self.top_k, mode=self.mode)
            attrs["chunks"] = [p.chunk.id for p in passages]

        messages = self.prompt.render(question=question, context=format_context(passages))
        with trace.span("generate", model=self.llm.model) as attrs:
            response = self.llm.complete(messages)
            attrs.update(
                prompt_tokens=response.prompt_tokens,
                completion_tokens=response.completion_tokens,
            )

        cited, invalid = parse_citations(response.text, len(passages))
        cost = (
            response.prompt_tokens * self.prices[0] + response.completion_tokens * self.prices[1]
        ) / 1_000_000
        abstained = is_abstention(response.text)
        self.tracer.finish(
            trace,
            output=response.text,
            prompt_tokens=response.prompt_tokens,
            completion_tokens=response.completion_tokens,
            cost_usd=round(cost, 8),
            abstained=abstained,
        )
        return Answer(
            question=question,
            text=response.text,
            passages=passages,
            cited=cited,
            invalid_citations=invalid,
            abstained=abstained,
            trace_id=trace.id,
            latency_ms=trace.duration_ms,
            prompt_tokens=response.prompt_tokens,
            completion_tokens=response.completion_tokens,
            cost_usd=cost,
        )
