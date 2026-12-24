import json

import pytest
from conftest import FakeLLM

from rag_evals.prompts import available_versions, load_prompt
from rag_evals.rag import RAGPipeline, is_abstention, parse_citations
from rag_evals.tracing import Tracer, percentile, summarize_traces


def test_citations_are_split_into_valid_and_invalid():
    assert parse_citations("Refund is 90% [1]. Fee is kept [3][1]. Also [9].", 4) == ([1, 3], [9])
    assert parse_citations("No citations here.", 4) == ([], [])


@pytest.mark.parametrize(
    "text",
    [
        "I don't have that information in the Northstar knowledge base.",
        "I do not have any information about that.",
        "That is not mentioned in the provided context.",
        "The context does not contain details about Goa.",
    ],
)
def test_abstentions_are_detected(text):
    assert is_abstention(text)


def test_real_answers_are_not_abstentions():
    assert not is_abstention("Yes, cats can travel in a carrier on daytime buses [1].")


def test_prompt_versions_load_and_render():
    assert {"v1", "v2"} <= set(available_versions())
    messages = load_prompt("v2").render(question="Q?", context="[1] text")
    assert messages[0]["role"] == "system" and "square brackets" in messages[0]["content"]
    assert "[1] text" in messages[1]["content"] and "Q?" in messages[1]["content"]
    with pytest.raises(ValueError):
        load_prompt("v99")


def test_pipeline_answers_with_sources_trace_and_cost(retriever, tmp_path):
    llm = FakeLLM(lambda messages, json_mode: "A pet ticket costs ₹250 [1].")
    trace_file = tmp_path / "traces.jsonl"
    pipeline = RAGPipeline(
        retriever,
        llm,
        load_prompt("v2"),
        top_k=3,
        tracer=Tracer(trace_file),
        price_input_per_1m=1.0,
        price_output_per_1m=2.0,
    )
    answer = pipeline.answer("How much is a pet ticket?")

    assert answer.cited == [1] and not answer.abstained
    assert answer.sources()[0]["doc_id"] == answer.passages[0].chunk.doc_id
    assert answer.cost_usd == pytest.approx((100 * 1.0 + 20 * 2.0) / 1_000_000)
    assert "[1] (" in llm.calls[0][1]["content"]  # numbered passages were sent to the model

    trace = json.loads(trace_file.read_text(encoding="utf-8"))
    assert [s["name"] for s in trace["spans"]] == ["retrieve", "generate"]
    assert trace["metadata"]["prompt_version"] == "v2"
    assert len(trace["spans"][0]["attributes"]["chunks"]) == 3


def test_trace_summary_groups_by_prompt_version(retriever, tmp_path):
    trace_file = tmp_path / "traces.jsonl"
    for version in ("v1", "v2", "v2"):
        RAGPipeline(
            retriever,
            FakeLLM(lambda m, j: "ok [1]"),
            load_prompt(version),
            tracer=Tracer(trace_file),
        ).answer("pets?")
    rows = {r["prompt_version"]: r for r in summarize_traces(trace_file)}
    assert rows["v1"]["requests"] == 1 and rows["v2"]["requests"] == 2
    assert rows["v2"]["avg_prompt_tokens"] == 100


def test_percentile_nearest_rank():
    values = [float(v) for v in range(1, 101)]
    assert percentile(values, 50) == 50 and percentile(values, 95) == 95
    assert percentile([], 95) == 0.0
