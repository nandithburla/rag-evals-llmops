import json
import re

import pytest
from conftest import GOLDEN_SET, KB_DIR, FakeLLM

from rag_evals.evaluation.dataset import load_golden_set
from rag_evals.evaluation.gate import check_gate, load_thresholds
from rag_evals.evaluation.judge import Judge, parse_json_object
from rag_evals.evaluation.metrics import retrieval_scores, summarize_retrieval
from rag_evals.evaluation.runner import render_markdown, run_full_eval, run_retrieval_eval
from rag_evals.prompts import load_prompt
from rag_evals.rag import RAGPipeline

# ---------------------------------------------------------------------- golden set quality


def test_golden_set_shape():
    items = load_golden_set(GOLDEN_SET)
    assert len(items) == 40
    assert len({i.id for i in items}) == 40
    assert sum(not i.answerable for i in items) == 5
    assert sum(i.type == "multi" for i in items) >= 2


def test_every_source_document_exists():
    docs = {p.stem for p in KB_DIR.glob("*.md")}
    for item in load_golden_set(GOLDEN_SET):
        assert set(item.source_docs) <= docs, item.id


# Answers that are calculated rather than quoted (5 kg x ₹40 = ₹200; ₹1,000 / 100 x 5 = 50).
CALCULATED = {"q10", "q28"}


def test_numbers_in_reference_answers_come_from_their_documents():
    """Catches typos in the golden set: a wrong reference answer makes every eval wrong."""
    for item in load_golden_set(GOLDEN_SET):
        if not item.answerable or item.id in CALCULATED:
            continue
        source = " ".join(
            (KB_DIR / f"{d}.md").read_text(encoding="utf-8") for d in item.source_docs
        )
        for number in re.findall(r"\d+(?:[.,:]\d+)?", item.reference_answer):
            assert number in source, f"{item.id}: {number} not found in {item.source_docs}"


# ---------------------------------------------------------------------- metrics and gate


def test_retrieval_scores():
    assert retrieval_scores(["a", "b"], ["b"]) == {
        "hit": 1.0,
        "reciprocal_rank": 0.5,
        "context_recall": 1.0,
    }
    assert retrieval_scores(["a", "c"], ["b", "c"])["context_recall"] == 0.5
    assert retrieval_scores(["x"], ["b"])["hit"] == 0.0
    with pytest.raises(ValueError):
        retrieval_scores(["a"], [])


def test_unanswerable_questions_are_left_out_of_retrieval_averages():
    rows = [
        {"answerable": True, "hit": 1.0, "reciprocal_rank": 1.0, "context_recall": 1.0},
        {"answerable": False},
    ]
    assert summarize_retrieval(rows) == {"hit_rate": 1.0, "mrr": 1.0, "context_recall": 1.0}


def test_gate_min_max_and_missing_values():
    thresholds = {
        "hit_rate": {"min": 0.9},
        "false_refusal_rate": {"max": 0.1},
        "faithfulness": {"min": 0.8},
    }
    results = {
        r.metric: r.passed
        for r in check_gate(
            {"hit_rate": 0.95, "false_refusal_rate": 0.2, "faithfulness": None}, thresholds
        )
    }
    assert results == {"hit_rate": True, "false_refusal_rate": False, "faithfulness": False}


def test_thresholds_file_is_valid():
    from conftest import ROOT

    for section in ("retrieval", "generation"):
        thresholds = load_thresholds(ROOT / "evals" / "thresholds.yaml", section)
        assert thresholds
        check_gate({}, thresholds)  # raises if a rule is malformed


def test_gate_report_shows_failures():
    gate = check_gate({"mrr": 0.5}, {"mrr": {"min": 0.9}})
    markdown = render_markdown("Retrieval eval", {"mrr": 0.5}, gate)
    assert "Quality gate: FAILED" in markdown and "**FAIL**" in markdown


# ---------------------------------------------------------------------- LLM judge


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ('{"score": 1}', {"score": 1}),
        (
            'Sure! Here it is: {"score": 0.5, "reason": "x"} Hope that helps',
            {"score": 0.5, "reason": "x"},
        ),
        ("no json at all", {}),
        ("[1, 2]", {}),
    ],
)
def test_parse_json_object(text, expected):
    assert parse_json_object(text) == expected


def test_faithfulness_is_share_of_supported_claims():
    reply = json.dumps(
        {"claims": [{"claim": "a", "supported": True}, {"claim": "b", "supported": False}]}
    )
    result = Judge(FakeLLM(lambda m, j: reply)).faithfulness("answer", "context")
    assert result.score == 0.5 and result.detail == ["b"]


def test_faithfulness_of_a_refusal_is_perfect():
    assert (
        Judge(FakeLLM(lambda m, j: '{"claims": []}')).faithfulness("I don't know", "c").score == 1.0
    )


def test_correctness_snaps_to_the_scale_and_handles_garbage():
    assert Judge(FakeLLM(lambda m, j: '{"score": 0.8}')).correctness("q", "r", "a").score == 1.0
    assert Judge(FakeLLM(lambda m, j: '{"score": 0.4}')).correctness("q", "r", "a").score == 0.5
    assert Judge(FakeLLM(lambda m, j: "I think it's good")).correctness("q", "r", "a").score is None


def test_judge_asks_for_json_mode():
    seen = []
    llm = FakeLLM(lambda m, json_mode: seen.append(json_mode) or '{"score": 1}')
    Judge(llm).correctness("q", "r", "a")
    assert seen == [True]


# ---------------------------------------------------------------------- end-to-end runner


def test_retrieval_eval_on_the_real_golden_set(retriever):
    rows, summary = run_retrieval_eval(retriever, load_golden_set(GOLDEN_SET), k=4, mode="hybrid")
    assert len(rows) == 40
    assert 0 <= summary["hit_rate"] <= 1 and summary["mode"] == "hybrid"


def test_full_eval_summary(retriever):
    items = [i for i in load_golden_set(GOLDEN_SET) if i.id in {"q01", "q02", "q36"}]

    def answer(messages, json_mode):
        if "Goa" in messages[-1]["content"]:
            return "I don't have that information in the Northstar knowledge base."
        return "You get 75% of the fare back [1]."

    def grade(messages, json_mode):
        prompt = messages[-1]["content"]
        if "grade a customer-support answer" in prompt:
            return (
                '{"score": 1, "reason": "ok"}'
                if "48 hours" in prompt and "30 hours" in prompt
                else '{"score": 0}'
            )
        return '{"claims": [{"claim": "75%", "supported": true}]}'

    pipeline = RAGPipeline(retriever, FakeLLM(answer), load_prompt("v2"))
    rows, summary = run_full_eval(pipeline, Judge(FakeLLM(grade)), items)

    assert summary["questions"] == 3
    assert summary["correctness"] == 0.5  # right for q01 (30 h), wrong for q02 (3 days)
    assert summary["faithfulness"] == 1.0
    assert summary["abstention_accuracy"] == 1.0  # q36 (Goa) correctly refused
    assert summary["false_refusal_rate"] == 0.0
    assert summary["citation_validity"] == 1.0
    assert summary["judge_parse_failures"] == 0
