"""Runs the evals and writes reports (JSON for machines, Markdown for people and CI)."""

from __future__ import annotations

import json
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from rag_evals.evaluation.dataset import GoldenItem
from rag_evals.evaluation.gate import GateResult
from rag_evals.evaluation.judge import Judge
from rag_evals.evaluation.metrics import mean, retrieval_scores, summarize_retrieval
from rag_evals.rag import RAGPipeline, format_context
from rag_evals.retrieval import Retriever
from rag_evals.tracing import percentile

Progress = Callable[[int, int, GoldenItem], None]


def run_retrieval_eval(
    retriever: Retriever, items: list[GoldenItem], *, k: int, mode: str
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    rows = []
    for item in items:
        retrieved = retriever.search(item.question, k=k, mode=mode)
        docs = [r.chunk.doc_id for r in retrieved]
        row: dict[str, Any] = {
            "id": item.id,
            "type": item.type,
            "answerable": item.answerable,
            "retrieved_docs": docs,
        }
        if item.answerable:
            row |= retrieval_scores(docs, item.source_docs)
        rows.append(row)
    summary = {"mode": mode, "k": k, "questions": len(items), **summarize_retrieval(rows)}
    return rows, summary


def run_full_eval(
    pipeline: RAGPipeline,
    judge: Judge,
    items: list[GoldenItem],
    progress: Progress | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    rows = []
    for index, item in enumerate(items, 1):
        if progress:
            progress(index, len(items), item)
        answer = pipeline.answer(item.question)
        docs = [p.chunk.doc_id for p in answer.passages]
        row: dict[str, Any] = {
            "id": item.id,
            "type": item.type,
            "answerable": item.answerable,
            "question": item.question,
            "answer": answer.text,
            "retrieved_docs": docs,
            "abstained": answer.abstained,
            "cited": answer.cited,
            "invalid_citations": answer.invalid_citations,
            "latency_ms": answer.latency_ms,
            "prompt_tokens": answer.prompt_tokens,
            "completion_tokens": answer.completion_tokens,
            "cost_usd": answer.cost_usd,
            "trace_id": answer.trace_id,
        }
        if item.answerable:
            row |= retrieval_scores(docs, item.source_docs)
            row["citation_valid"] = 1.0 if answer.cited and not answer.invalid_citations else 0.0
            correctness = judge.correctness(item.question, item.reference_answer, answer.text)
            faithfulness = judge.faithfulness(answer.text, format_context(answer.passages))
            row |= {
                "correctness": correctness.score,
                "correctness_reason": correctness.detail,
                "faithfulness": faithfulness.score,
                "unsupported_claims": faithfulness.detail,
            }
        rows.append(row)

    answerable = [r for r in rows if r["answerable"]]
    unanswerable = [r for r in rows if not r["answerable"]]
    latencies = [r["latency_ms"] for r in rows]
    summary = {
        "prompt_version": pipeline.prompt.version,
        "retrieval_mode": pipeline.mode,
        "model": pipeline.llm.model,
        "judge_model": judge.model or pipeline.llm.model,
        "questions": len(rows),
        **summarize_retrieval(rows),
        "correctness": mean(r["correctness"] for r in answerable),
        "faithfulness": mean(r["faithfulness"] for r in answerable),
        "citation_validity": mean(r["citation_valid"] for r in answerable),
        "abstention_accuracy": mean(1.0 if r["abstained"] else 0.0 for r in unanswerable),
        "false_refusal_rate": mean(1.0 if r["abstained"] else 0.0 for r in answerable),
        "judge_parse_failures": sum(
            1 for r in answerable if r["correctness"] is None or r["faithfulness"] is None
        ),
        "p50_latency_ms": round(percentile(latencies, 50), 1),
        "p95_latency_ms": round(percentile(latencies, 95), 1),
        "avg_tokens": mean(r["prompt_tokens"] + r["completion_tokens"] for r in rows),
        "cost_per_1k_questions_usd": round(sum(r["cost_usd"] for r in rows) / len(rows) * 1000, 4)
        if rows
        else 0.0,
    }
    return rows, summary


def _fmt(value: Any) -> str:
    if value is None:
        return "n/a"
    if isinstance(value, float):
        return f"{value:.3f}".rstrip("0").rstrip(".") if value % 1 else f"{value:.0f}"
    return str(value)


def render_markdown(title: str, summary: dict[str, Any], gate: list[GateResult] | None) -> str:
    lines = [f"## {title}", "", "| Metric | Value |", "|---|---|"]
    lines += [f"| {key} | {_fmt(value)} |" for key, value in summary.items()]
    if gate:
        verdict = "PASSED" if all(g.passed for g in gate) else "FAILED"
        lines += ["", f"### Quality gate: {verdict}", "", "| Metric | Value | Rule | Result |"]
        lines.append("|---|---|---|---|")
        for g in gate:
            sign = ">=" if g.rule == "min" else "<="
            mark = "pass" if g.passed else "**FAIL**"
            lines.append(f"| {g.metric} | {_fmt(g.value)} | {sign} {g.threshold} | {mark} |")
    return "\n".join(lines) + "\n"


def write_report(
    out_dir: Path,
    name: str,
    summary: dict[str, Any],
    rows: list[dict[str, Any]],
    markdown: str,
) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    path = out_dir / f"{stamp}-{name}.json"
    path.write_text(
        json.dumps({"summary": summary, "rows": rows}, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    path.with_suffix(".md").write_text(markdown, encoding="utf-8")
    return path
