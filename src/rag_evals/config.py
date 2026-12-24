"""Settings read from environment variables (or a local .env file)."""

from __future__ import annotations

import os
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parents[2]

RETRIEVAL_MODES = ("vector", "bm25", "hybrid")


@dataclass(frozen=True)
class Settings:
    llm_base_url: str
    llm_api_key: str
    llm_model: str
    judge_model: str
    embed_model: str
    kb_dir: Path
    evals_dir: Path
    cache_dir: Path
    trace_file: Path
    prompt_version: str
    retrieval_mode: str
    top_k: int
    # USD per 1M tokens, used for the cost estimate in traces and eval reports
    price_input_per_1m: float
    price_output_per_1m: float

    def with_overrides(self, **overrides: Any) -> Settings:
        return replace(self, **{k: v for k, v in overrides.items() if v is not None})


def _path(name: str, default: Path) -> Path:
    value = os.getenv(name)
    return Path(value).resolve() if value else default


def load_settings() -> Settings:
    load_dotenv()
    model = os.getenv("LLM_MODEL", "openai/gpt-4o-mini")
    mode = os.getenv("RETRIEVAL_MODE", "hybrid")
    if mode not in RETRIEVAL_MODES:
        raise ValueError(f"RETRIEVAL_MODE must be one of {RETRIEVAL_MODES}, got {mode!r}")
    return Settings(
        llm_base_url=os.getenv("LLM_BASE_URL", "https://openrouter.ai/api/v1"),
        llm_api_key=os.getenv("LLM_API_KEY", ""),
        llm_model=model,
        judge_model=os.getenv("JUDGE_MODEL", model),
        embed_model=os.getenv("EMBED_MODEL", "BAAI/bge-small-en-v1.5"),
        kb_dir=_path("KB_DIR", PROJECT_ROOT / "knowledge_base"),
        evals_dir=_path("EVALS_DIR", PROJECT_ROOT / "evals"),
        cache_dir=_path("CACHE_DIR", PROJECT_ROOT / ".cache"),
        trace_file=_path("TRACE_FILE", PROJECT_ROOT / ".cache" / "traces.jsonl"),
        prompt_version=os.getenv("PROMPT_VERSION", "v2"),
        retrieval_mode=mode,
        top_k=int(os.getenv("TOP_K", "4")),
        price_input_per_1m=float(os.getenv("PRICE_INPUT_PER_1M", "0.15")),
        price_output_per_1m=float(os.getenv("PRICE_OUTPUT_PER_1M", "0.60")),
    )
