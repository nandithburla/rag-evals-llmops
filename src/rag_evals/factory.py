"""Builds the real components from settings (kept apart so tests can inject fakes)."""

from __future__ import annotations

from rag_evals.config import Settings
from rag_evals.embeddings import FastEmbedEmbedder
from rag_evals.llm import OpenAICompatibleLLM
from rag_evals.prompts import load_prompt
from rag_evals.rag import RAGPipeline
from rag_evals.retrieval import Retriever, load_retriever
from rag_evals.tracing import Tracer


def build_retriever(settings: Settings) -> Retriever:
    embedder = FastEmbedEmbedder(settings.embed_model, cache_dir=settings.cache_dir / "models")
    return load_retriever(settings.kb_dir, embedder, settings.cache_dir)


def build_llm(settings: Settings) -> OpenAICompatibleLLM:
    return OpenAICompatibleLLM(settings.llm_base_url, settings.llm_api_key, settings.llm_model)


def build_pipeline(settings: Settings, retriever: Retriever | None = None) -> RAGPipeline:
    return RAGPipeline(
        retriever or build_retriever(settings),
        build_llm(settings),
        load_prompt(settings.prompt_version),
        top_k=settings.top_k,
        mode=settings.retrieval_mode,
        tracer=Tracer(settings.trace_file),
        price_input_per_1m=settings.price_input_per_1m,
        price_output_per_1m=settings.price_output_per_1m,
    )
