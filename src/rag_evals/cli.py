"""Command line.

rag index                              build (or reuse) the search index
rag ask "Can I bring my cat?"          answer one question
rag eval retrieval --mode all          compare retrieval modes (no LLM needed)
rag eval retrieval --gate              retrieval quality gate (used in CI on every PR)
rag eval full --limit 10               answers + LLM-judged metrics
rag eval full --gate                   full quality gate
rag traces                             latency / tokens / cost from recorded traces
rag serve                              start the HTTP API
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

from rich.console import Console
from rich.table import Table

from rag_evals.config import RETRIEVAL_MODES, Settings, load_settings
from rag_evals.evaluation.dataset import load_golden_set
from rag_evals.evaluation.gate import GateResult, check_gate, load_thresholds
from rag_evals.evaluation.judge import Judge
from rag_evals.evaluation.runner import (
    render_markdown,
    run_full_eval,
    run_retrieval_eval,
    write_report,
)
from rag_evals.tracing import summarize_traces

console = Console()


def _settings(args: argparse.Namespace) -> Settings:
    return load_settings().with_overrides(
        prompt_version=getattr(args, "prompt", None),
        retrieval_mode=getattr(args, "mode", None)
        if getattr(args, "mode", None) != "all"
        else None,
        top_k=getattr(args, "k", None),
    )


def _publish(markdown: str) -> None:
    """Show the report in the GitHub Actions run summary when running in CI."""
    summary_file = os.getenv("GITHUB_STEP_SUMMARY")
    if summary_file:
        with open(summary_file, "a", encoding="utf-8") as f:
            f.write(markdown + "\n")


def _print_gate(results: list[GateResult]) -> bool:
    table = Table(title="Quality gate")
    for column in ("metric", "value", "rule", "result"):
        table.add_column(column)
    for r in results:
        value = "n/a" if r.value is None else f"{r.value:.3f}"
        sign = ">=" if r.rule == "min" else "<="
        result = "[green]pass[/]" if r.passed else "[bold red]FAIL[/]"
        table.add_row(r.metric, value, f"{sign} {r.threshold}", result)
    console.print(table)
    return all(r.passed for r in results)


def cmd_index(args: argparse.Namespace) -> int:
    from rag_evals.factory import build_retriever

    retriever = build_retriever(_settings(args))
    docs = {c.doc_id for c in retriever.chunks}
    console.print(f"Indexed {len(retriever.chunks)} chunks from {len(docs)} documents.")
    return 0


def cmd_ask(args: argparse.Namespace) -> int:
    from rag_evals.factory import build_pipeline

    answer = build_pipeline(_settings(args)).answer(args.question)
    console.print(answer.text)
    for source in answer.sources():
        console.print(f"[dim]  [{source['n']}] {source['doc_id']} > {source['section']}[/]")
    console.print(
        f"[dim]{answer.latency_ms:.0f} ms | {answer.prompt_tokens}+{answer.completion_tokens} "
        f"tokens | ${answer.cost_usd:.6f} | trace {answer.trace_id}[/]"
    )
    return 0


def cmd_eval_retrieval(args: argparse.Namespace) -> int:
    from rag_evals.factory import build_retriever

    settings = _settings(args)
    items = load_golden_set(settings.evals_dir / "golden_set.jsonl")
    retriever = build_retriever(settings)
    modes = RETRIEVAL_MODES if args.mode == "all" else (settings.retrieval_mode,)

    table = Table(title=f"Retrieval quality on {len(items)} questions (k={settings.top_k})")
    for column in ("mode", "hit_rate", "mrr", "context_recall"):
        table.add_column(column)
    summaries = {}
    for mode in modes:
        rows, summary = run_retrieval_eval(retriever, items, k=settings.top_k, mode=mode)
        summaries[mode] = (rows, summary)
        table.add_row(mode, *(f"{summary[m]:.3f}" for m in ("hit_rate", "mrr", "context_recall")))
        misses = [r["id"] for r in rows if r["answerable"] and r["context_recall"] < 1]
        if misses and args.verbose:
            console.print(f"[yellow]{mode}: incomplete retrieval for {', '.join(misses)}[/]")
    console.print(table)

    if not args.gate:
        return 0
    rows, summary = summaries[settings.retrieval_mode]
    gate = check_gate(summary, load_thresholds(settings.evals_dir / "thresholds.yaml", "retrieval"))
    markdown = render_markdown("Retrieval eval", summary, gate)
    write_report(
        settings.evals_dir / "reports", f"retrieval-{summary['mode']}", summary, rows, markdown
    )
    _publish(markdown)
    return 0 if _print_gate(gate) else 1


def cmd_eval_full(args: argparse.Namespace) -> int:
    from rag_evals.factory import build_llm, build_pipeline

    settings = _settings(args)
    items = load_golden_set(settings.evals_dir / "golden_set.jsonl")
    if args.ids:
        wanted = set(args.ids.split(","))
        items = [i for i in items if i.id in wanted]
    if args.limit:
        items = items[: args.limit]

    pipeline = build_pipeline(settings)
    judge = Judge(build_llm(settings), model=settings.judge_model)

    def progress(i: int, total: int, item) -> None:
        console.print(f"[dim]{i:>2}/{total} {item.id} {item.question[:70]}[/]")

    rows, summary = run_full_eval(pipeline, judge, items, progress=progress)
    gate = (
        check_gate(summary, load_thresholds(settings.evals_dir / "thresholds.yaml", "generation"))
        if args.gate
        else None
    )
    markdown = render_markdown(
        f"Full eval: prompt {summary['prompt_version']}, {summary['retrieval_mode']} retrieval",
        summary,
        gate,
    )
    path = write_report(
        settings.evals_dir / "reports",
        f"full-{summary['prompt_version']}-{summary['retrieval_mode']}",
        summary,
        rows,
        markdown,
    )
    _publish(markdown)

    table = Table(title=f"Full eval ({len(items)} questions)")
    table.add_column("metric")
    table.add_column("value")
    for key, value in summary.items():
        table.add_row(key, "n/a" if value is None else str(value))
    console.print(table)
    for row in rows:
        if row["answerable"] and (row.get("correctness") or 0) < 1:
            console.print(
                f"[yellow]{row['id']} correctness={row.get('correctness')}[/] {row['answer'][:160]}"
            )
        if not row["answerable"] and not row["abstained"]:
            console.print(f"[red]{row['id']} should have abstained:[/] {row['answer'][:160]}")
    console.print(f"[dim]Report: {path}[/]")
    return 0 if gate is None or _print_gate(gate) else 1


def cmd_traces(args: argparse.Namespace) -> int:
    settings = _settings(args)
    rows = summarize_traces(settings.trace_file)
    if not rows:
        console.print("No traces yet. Run 'rag ask' or 'rag eval full' first.")
        return 0
    table = Table(title=f"Traces ({settings.trace_file})")
    for column in rows[0]:
        table.add_column(column)
    for row in rows:
        table.add_row(*(str(v) for v in row.values()))
    console.print(table)
    return 0


def cmd_serve(args: argparse.Namespace) -> int:
    import uvicorn

    uvicorn.run("rag_evals.api:app", host=args.host, port=args.port)
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="rag", description="RAG service with an eval suite.")
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("index", help="build or reuse the search index").set_defaults(func=cmd_index)

    ask = sub.add_parser("ask", help="answer one question")
    ask.add_argument("question")
    ask.add_argument("--prompt")
    ask.add_argument("--mode", choices=RETRIEVAL_MODES)
    ask.add_argument("--k", type=int)
    ask.set_defaults(func=cmd_ask)

    ev = sub.add_parser("eval", help="run evaluations").add_subparsers(dest="kind", required=True)
    ret = ev.add_parser("retrieval", help="retrieval metrics only (no LLM, free)")
    ret.add_argument("--mode", choices=(*RETRIEVAL_MODES, "all"))
    ret.add_argument("--k", type=int)
    ret.add_argument("--gate", action="store_true", help="fail (exit 1) below the thresholds")
    ret.add_argument("--verbose", action="store_true", help="list questions with missed documents")
    ret.set_defaults(func=cmd_eval_retrieval)

    full = ev.add_parser("full", help="answers + LLM-judged metrics")
    full.add_argument("--prompt")
    full.add_argument("--mode", choices=RETRIEVAL_MODES)
    full.add_argument("--k", type=int)
    full.add_argument("--limit", type=int, help="only the first N questions")
    full.add_argument("--ids", help="comma-separated question ids, e.g. q01,q36")
    full.add_argument("--gate", action="store_true")
    full.set_defaults(func=cmd_eval_full)

    sub.add_parser("traces", help="latency, tokens and cost summary").set_defaults(func=cmd_traces)

    serve = sub.add_parser("serve", help="start the HTTP API")
    serve.add_argument("--host", default="127.0.0.1")
    serve.add_argument("--port", type=int, default=8000)
    serve.set_defaults(func=cmd_serve)
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    try:
        sys.exit(args.func(args))
    except (RuntimeError, ValueError, FileNotFoundError) as exc:
        console.print(f"[red]{exc}[/]")
        sys.exit(2)


if __name__ == "__main__":
    main()


__all__ = ["main", "build_parser", "Path"]
