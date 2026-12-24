<div align="center">

# RAG with Evals: a support bot that proves its answers are right

**A question-answering service over company documents, plus an evaluation suite that measures
retrieval and answer quality, and fails CI when a change makes either worse.**

[![CI](https://github.com/nandithburla/rag-evals-llmops/actions/workflows/ci.yml/badge.svg)](https://github.com/nandithburla/rag-evals-llmops/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-API-009688?logo=fastapi&logoColor=white)
![Evals](https://img.shields.io/badge/evals-40%20golden%20questions-6E56CF)
![Tests](https://img.shields.io/badge/tests-45%20passing-16a34a)

</div>

```text
$ rag ask "Northstar cancelled my bus. How much do I get back and when?"
A 100% refund, including the convenience fee, within 3 working days [1].
  [1] cancellation-and-refunds > Trips cancelled by Northstar

$ rag ask "Who is the CEO of Northstar Coaches?"
I don't have that information in the Northstar knowledge base.
```

---

## The problem

Building a RAG chatbot takes an afternoon. Knowing whether it **gives correct answers**, and whether
yesterday's prompt tweak quietly made it worse, is the hard part. Most RAG demos have no answer to
"how do you know it works?"

This project answers that with numbers:

- **A golden set of 40 questions** with known answers, including 5 that **can't** be answered from
  the documents. For those, the right behaviour is to say "I don't know", not to make something up.
- **Retrieval metrics** that need no LLM: free, deterministic, and run on every pull request.
- **Answer metrics** judged by an LLM: correctness, faithfulness (no made-up facts),
  citations, abstention.
- **A quality gate in CI.** If a metric drops below its threshold, the build fails.
- **Tracing:** every request is logged with timed steps, token counts and cost.

## The knowledge base

12 policy documents for **Northstar Coaches, a fictional bus company**: refunds, rescheduling,
luggage, pets, children's fares, delays, lost and found, accessibility, loyalty, onboard services,
booking and complaints. I wrote them myself, so every golden answer is known exactly, and a test
checks that every number in a reference answer really appears in its source document.

## Architecture

```mermaid
flowchart LR
    Q([Question]) --> R

    subgraph RAG[RAG pipeline]
        R[Hybrid retrieval<br/>vector + BM25 + RRF] --> P[Prompt vN<br/>numbered passages]
        P --> L[LLM]
        L --> C[Citation check<br/>abstention check]
    end

    KB[(12 policy docs<br/>36 chunks)] --> R
    C --> A([Answer + sources])
    RAG -. spans, tokens, cost .-> T[(traces.jsonl)]

    subgraph EVAL[Eval suite]
        G[(Golden set<br/>40 questions)] --> M1[Retrieval metrics<br/>hit rate, MRR, recall]
        G --> M2[LLM judge<br/>correctness, faithfulness]
        M1 --> GATE{Quality gate<br/>thresholds.yaml}
        M2 --> GATE
    end

    RAG --> EVAL
    GATE -->|below threshold| FAIL([CI fails])
```

| Part | File | What it does |
|---|---|---|
| Chunking | [`chunking.py`](src/rag_evals/chunking.py) | One chunk per section; long sections split with overlap; title + heading kept |
| Embeddings | [`embeddings.py`](src/rag_evals/embeddings.py) | `bge-small-en-v1.5` via FastEmbed: runs on CPU, no API key |
| Retrieval | [`retrieval.py`](src/rag_evals/retrieval.py) | Vector search, BM25 keyword search, and hybrid (Reciprocal Rank Fusion); cached index |
| Prompts | [`prompts/v1.yaml`, `v2.yaml`](src/rag_evals/prompts/) | Versioned prompts: a prompt change is a reviewed diff with eval scores |
| Pipeline | [`rag.py`](src/rag_evals/rag.py) | Retrieve → prompt → generate → parse citations → detect "I don't know" |
| Tracing | [`tracing.py`](src/rag_evals/tracing.py) | One JSON line per request: timed spans, tokens, cost |
| Evals | [`evaluation/`](src/rag_evals/evaluation/) | Golden set loader, metrics, LLM judge, runner, quality gate |
| API | [`api.py`](src/rag_evals/api.py) | FastAPI `POST /ask`, `GET /health` |

## Metrics

| Metric | Question it answers | How |
|---|---|---|
| `hit_rate` | Did we find at least one right document? | Deterministic |
| `mrr` | How high was the first right document ranked? | Deterministic |
| `context_recall` | Did we find *all* the documents the answer needs? | Deterministic |
| `correctness` | Does the answer match the reference answer? (1 / 0.5 / 0) | LLM judge |
| `faithfulness` | Is every claim backed by the retrieved passages? (catches hallucination) | LLM judge |
| `citation_validity` | Does the answer cite passages, and only ones that exist? | Deterministic |
| `abstention_accuracy` | On unanswerable questions, does it say "I don't know"? | Deterministic |
| `false_refusal_rate` | On answerable questions, does it wrongly say "I don't know"? | Deterministic |
| latency, tokens, cost | p50 / p95 latency, tokens per question, cost per 1,000 questions | From traces |

## Results

### Retrieval: the evals found a bug in my hybrid search

Hybrid search (vector + keyword) is supposed to beat either one alone. My first version **scored worse than vector search alone**:

| Mode (top 4) | hit_rate | mrr | context_recall |
|---|---|---|---|
| vector | 0.971 | 0.971 | 0.943 |
| bm25 | 0.943 | 0.845 | 0.929 |
| hybrid (first version) | 0.943 | 0.929 | 0.929 |

Looking at the failed questions showed two causes:
1. **"bicycle" didn't match "Bicycles"** (and "year" didn't match "years"): the keyword search had no plural handling.
2. **When keyword search found nothing at all,** it still returned an arbitrary order of all chunks,
   and Reciprocal Rank Fusion mixed that noise into the hybrid ranking.

After plural folding and dropping zero-score chunks from the keyword ranking:

| Mode (top 4) | hit_rate | mrr | context_recall |
|---|---|---|---|
| vector | 0.971 | 0.971 | 0.943 |
| bm25 | **0.971** | **0.917** | **0.957** |
| **hybrid** | **1.000** | **0.964** | **0.986** |

Hybrid now finds a right document for **every** answerable question. The retrieval gate
(`hit_rate ≥ 0.95`, `context_recall ≥ 0.95`) would have **failed the first version**, which is the point:
the same mistake can't come back unnoticed.

### Answer quality

Full eval of all 40 questions with a **local model** (Qwen2.5 7B via Ollama, also used as judge), prompt v2, hybrid retrieval:

| Metric | Score |
|---|---|
| correctness | **0.829** |
| faithfulness | **0.957** |
| citation_validity | 0.943 |
| abstention_accuracy | **1.000** (all 5 unanswerable questions refused) |
| false_refusal_rate | 0.057 (2 of 35 answerable questions wrongly refused) |
| judge parse failures | 0 |
| latency p50 / p95 | 2.8 s / 6.3 s |
| tokens per question | 386 |

What the per-question report showed:
- **Reasoning over conditions is the weak spot.** "Can I take my dog on the 22:00 bus?" was refused, and
  "a 10 kg dog" was wrongly allowed (limit 8 kg). The passages were retrieved correctly; the small
  model failed to compare the numbers. That is a model limit, not a retrieval bug, and the eval separates the two.
- **Hallucination was rare.** Faithfulness 0.957 and every unanswerable question refused.

These are the baseline for the answer gate in [`thresholds.yaml`](evals/thresholds.yaml).
A stronger hosted model is expected to score higher; the same command measures it.

## The CI quality gate

[`ci.yml`](.github/workflows/ci.yml) runs three jobs:

| Job | When | Needs a key? |
|---|---|---|
| Lint + 45 unit tests (Ubuntu and Windows) | every push and pull request | no |
| **Retrieval gate**: compares all modes, fails below thresholds | every push and pull request | no |
| **Answer gate**: full 40-question eval with LLM judge | push to `main` and manual runs | yes: `LLM_API_KEY` secret (skips with a notice if missing) |

Thresholds live in [`evals/thresholds.yaml`](evals/thresholds.yaml), just below the measured scores, so normal
noise passes but a real regression fails. The run's Markdown report appears in the GitHub Actions summary,
and the full per-question JSON is uploaded as an artifact.

## Run it

Needs Python 3.11+ and [uv](https://docs.astral.sh/uv/).

```bash
git clone https://github.com/nandithburla/rag-evals-llmops.git
cd rag-evals-llmops
uv sync
cp .env.example .env        # Windows PowerShell: copy .env.example .env
```

Put an API key in `.env`, or point it at a local Ollama model (example in `.env.example`). Then:

```bash
uv run rag index                                  # build the search index (downloads a 67 MB model once)
uv run rag ask "Can I bring my cat on the bus?"   # one answer with sources, latency, tokens, cost
uv run rag eval retrieval --mode all              # compare vector / bm25 / hybrid (no LLM needed)
uv run rag eval full --limit 10                   # answers + LLM-judged metrics
uv run rag eval full --prompt v1                  # same eval with another prompt version
uv run rag traces                                 # latency / tokens / cost per prompt version
uv run rag serve                                  # API on http://127.0.0.1:8000/docs
```

```bash
curl -X POST http://127.0.0.1:8000/ask -H "Content-Type: application/json" \
     -d '{"question": "How much luggage can I carry for free?"}'
```

## Project structure

```text
rag-evals-llmops/
├── knowledge_base/             # 12 fictional policy documents
├── evals/
│   ├── golden_set.jsonl        # 40 questions: 33 single-doc, 2 multi-doc, 5 unanswerable
│   ├── thresholds.yaml         # the quality gate
│   └── results/                # baseline eval reports kept in the repo
├── src/rag_evals/
│   ├── chunking.py  embeddings.py  retrieval.py  rag.py  tracing.py  llm.py
│   ├── prompts/                # v1.yaml, v2.yaml
│   ├── evaluation/             # dataset, metrics, judge, runner, gate
│   ├── api.py  cli.py  config.py  factory.py
├── tests/                      # 45 tests, no network or API key needed
└── .github/workflows/ci.yml
```

## Key decisions and trade-offs

- **Deterministic metrics gate every PR, LLM-judged metrics gate `main`.** Retrieval metrics are free,
  fast and identical on every run, so they can block pull requests. LLM-judged metrics cost money and
  vary slightly between runs, so they run where a key exists.
- **The golden set is tested too.** A wrong reference answer silently corrupts every eval, so a test
  checks that every number in a reference answer appears in its source document.
- **Abstention is measured both ways.** A bot that always says "I don't know" never hallucinates, so
  `abstention_accuracy` is paired with `false_refusal_rate`.
- **A judge reply that can't be parsed counts as missing, never as a pass.** Missing metrics fail the gate.
- **Hand-rolled metrics and tracing instead of a framework.** Each metric is a few readable lines I can
  explain and test; the trace format maps directly onto hosted tracing tools if needed later.
- **NumPy vector index instead of a vector database.** 36 chunks fit in memory; the retriever interface would
  let pgvector or a dedicated vector DB slot in for a larger corpus.

## Limitations and next steps

- 40 questions is enough to catch regressions, not to estimate accuracy precisely: one question is 2.5 points.
- The knowledge base is synthetic. Real documents bring tables, PDFs and contradictions.
- When the judge is the same model as the one being tested, it can be lenient with its own mistakes. A
  stronger, different judge model is better (`JUDGE_MODEL`).
- **Next:** export traces to a hosted dashboard, add a reranker, and grow the golden set from real user questions.

---

<div align="center">
Built by <a href="https://github.com/nandithburla">Nandith Burla</a> · <a href="https://linkedin.com/in/nandithburla">LinkedIn</a>
</div>
