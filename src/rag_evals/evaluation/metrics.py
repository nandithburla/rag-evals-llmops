"""Deterministic metrics: no LLM needed, so they are free, fast and identical on every run.

Retrieval (answerable questions only):
  hit_rate        share of questions where at least one correct document is in the top k
  mrr             mean reciprocal rank of the first correct document
                  (1.0 = always ranked first)
  context_recall  share of the needed documents that were retrieved
                  (matters for questions that need two documents)

Answer behaviour:
  citation_validity    answerable questions answered with >= 1 citation and no citation to a
                       passage that does not exist
  abstention_accuracy  unanswerable questions where the answer correctly says "I don't know"
  false_refusal_rate   answerable questions where the answer wrongly says "I don't know"
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence


def retrieval_scores(retrieved_docs: Sequence[str], gold_docs: Sequence[str]) -> dict[str, float]:
    gold = set(gold_docs)
    if not gold:
        raise ValueError("retrieval metrics need at least one gold document")
    first_rank = next((rank for rank, d in enumerate(retrieved_docs, 1) if d in gold), None)
    return {
        "hit": 1.0 if first_rank else 0.0,
        "reciprocal_rank": 1.0 / first_rank if first_rank else 0.0,
        "context_recall": len(gold & set(retrieved_docs)) / len(gold),
    }


def mean(values: Iterable[float | None]) -> float | None:
    kept = [v for v in values if v is not None]
    return round(sum(kept) / len(kept), 4) if kept else None


def summarize_retrieval(rows: list[dict]) -> dict[str, float | None]:
    answerable = [r for r in rows if r["answerable"]]
    return {
        "hit_rate": mean(r["hit"] for r in answerable),
        "mrr": mean(r["reciprocal_rank"] for r in answerable),
        "context_recall": mean(r["context_recall"] for r in answerable),
    }
