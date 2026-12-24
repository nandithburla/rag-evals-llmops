"""Chat model client for any OpenAI-compatible endpoint (OpenRouter, Groq, OpenAI, Ollama...)."""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Protocol


@dataclass(frozen=True)
class LLMResponse:
    text: str
    prompt_tokens: int
    completion_tokens: int
    latency_ms: float
    model: str


class LLMClient(Protocol):
    model: str

    def complete(
        self, messages: list[dict[str, str]], *, json_mode: bool = False, model: str | None = None
    ) -> LLMResponse: ...


class OpenAICompatibleLLM:
    def __init__(self, base_url: str, api_key: str, model: str, timeout: float = 180):
        if not api_key:
            raise RuntimeError(
                "LLM_API_KEY is not set. Copy .env.example to .env and fill it in "
                "(for a local Ollama server any value works, e.g. 'ollama')."
            )
        from openai import OpenAI

        self.model = model
        self._client = OpenAI(base_url=base_url, api_key=api_key, timeout=timeout, max_retries=2)

    def complete(
        self, messages: list[dict[str, str]], *, json_mode: bool = False, model: str | None = None
    ) -> LLMResponse:
        kwargs: dict = {"model": model or self.model, "messages": messages, "temperature": 0}
        if json_mode:
            kwargs["response_format"] = {"type": "json_object"}
        start = time.perf_counter()
        response = self._client.chat.completions.create(**kwargs)
        latency_ms = (time.perf_counter() - start) * 1000
        usage = response.usage
        return LLMResponse(
            text=response.choices[0].message.content or "",
            prompt_tokens=usage.prompt_tokens if usage else 0,
            completion_tokens=usage.completion_tokens if usage else 0,
            latency_ms=latency_ms,
            model=response.model or kwargs["model"],
        )
