"""Lightweight tracing: one JSON line per request, with a timed span per step.

    {"id": "...", "name": "rag.answer", "duration_ms": 812.4,
     "spans": [{"name": "retrieve", "duration_ms": 9.1, "attributes": {...}},
               {"name": "generate", "duration_ms": 801.0, "attributes": {...}}],
     "metadata": {"prompt_version": "v2", "model": "...", "cost_usd": 0.00007}}

The same fields map directly onto hosted tracing tools (spans, attributes, token usage),
so exporting to one later is a small adapter, not a redesign.
"""

from __future__ import annotations

import json
import math
import time
import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any


@dataclass
class Span:
    name: str
    duration_ms: float = 0.0
    attributes: dict[str, Any] = field(default_factory=dict)


@dataclass
class Trace:
    name: str
    input: str
    metadata: dict[str, Any] = field(default_factory=dict)
    id: str = field(default_factory=lambda: uuid.uuid4().hex[:16])
    started_at: str = field(default_factory=lambda: datetime.now(UTC).isoformat(timespec="seconds"))
    spans: list[Span] = field(default_factory=list)
    output: str = ""
    duration_ms: float = 0.0
    _start: float = field(default_factory=time.perf_counter, repr=False)

    @contextmanager
    def span(self, name: str, **attributes: Any) -> Iterator[dict[str, Any]]:
        span = Span(name, attributes=dict(attributes))
        start = time.perf_counter()
        try:
            yield span.attributes
        finally:
            span.duration_ms = round((time.perf_counter() - start) * 1000, 2)
            self.spans.append(span)

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data.pop("_start")
        return data


class Tracer:
    def __init__(self, path: Path | None = None):
        self.path = path

    def start(self, name: str, input: str, **metadata: Any) -> Trace:
        return Trace(name=name, input=input, metadata=metadata)

    def finish(self, trace: Trace, output: str, **metadata: Any) -> Trace:
        trace.output = output
        trace.metadata.update(metadata)
        trace.duration_ms = round((time.perf_counter() - trace._start) * 1000, 2)
        if self.path:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self.path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(trace.to_dict(), ensure_ascii=False) + "\n")
        return trace


def percentile(values: list[float], pct: float) -> float:
    """Nearest-rank percentile (no interpolation), e.g. pct=95 for p95."""
    if not values:
        return 0.0
    ordered = sorted(values)
    rank = max(1, math.ceil(pct / 100 * len(ordered)))
    return ordered[rank - 1]


def summarize_traces(path: Path) -> list[dict[str, Any]]:
    """Latency, tokens and cost per (prompt version, model, retrieval mode)."""
    if not path.exists():
        return []
    groups: dict[tuple[str, str, str], list[dict[str, Any]]] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        trace = json.loads(line)
        meta = trace.get("metadata", {})
        key = (
            meta.get("prompt_version", "?"),
            meta.get("model", "?"),
            meta.get("retrieval_mode", "?"),
        )
        groups.setdefault(key, []).append(trace)

    rows = []
    for (version, model, mode), traces in sorted(groups.items()):
        latencies = [t["duration_ms"] for t in traces]
        prompt_tokens = [t["metadata"].get("prompt_tokens", 0) for t in traces]
        completion_tokens = [t["metadata"].get("completion_tokens", 0) for t in traces]
        cost = sum(t["metadata"].get("cost_usd", 0.0) for t in traces)
        rows.append(
            {
                "prompt_version": version,
                "model": model,
                "retrieval_mode": mode,
                "requests": len(traces),
                "p50_ms": round(percentile(latencies, 50), 1),
                "p95_ms": round(percentile(latencies, 95), 1),
                "avg_prompt_tokens": round(sum(prompt_tokens) / len(traces), 1),
                "avg_completion_tokens": round(sum(completion_tokens) / len(traces), 1),
                "cost_per_1k_requests_usd": round(cost / len(traces) * 1000, 4),
            }
        )
    return rows
