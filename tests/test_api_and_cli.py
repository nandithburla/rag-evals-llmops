from conftest import FakeLLM
from fastapi.testclient import TestClient

from rag_evals.api import create_app
from rag_evals.cli import build_parser
from rag_evals.prompts import load_prompt
from rag_evals.rag import RAGPipeline


def make_client(retriever, reply="Cats travel in a carrier [1]."):
    return TestClient(
        create_app(lambda: RAGPipeline(retriever, FakeLLM(lambda m, j: reply), load_prompt("v2")))
    )


def test_health(retriever):
    assert make_client(retriever).get("/health").json() == {"status": "ok"}


def test_ask_returns_answer_sources_and_trace(retriever):
    body = make_client(retriever).post("/ask", json={"question": "Can I bring my cat?"}).json()
    assert body["answer"].startswith("Cats")
    assert body["sources"][0]["n"] == 1 and body["sources"][0]["doc_id"]
    assert body["abstained"] is False and len(body["trace_id"]) == 16


def test_ask_marks_refusals(retriever):
    client = make_client(
        retriever, "I don't have that information in the Northstar knowledge base."
    )
    body = client.post("/ask", json={"question": "Who is the CEO?"}).json()
    assert body["abstained"] is True and body["sources"] == []


def test_ask_validates_input(retriever):
    client = make_client(retriever)
    assert client.post("/ask", json={"question": "hi"}).status_code == 422
    assert client.post("/ask", json={}).status_code == 422


def test_cli_parses_eval_commands():
    args = build_parser().parse_args(["eval", "retrieval", "--mode", "all", "--gate"])
    assert args.kind == "retrieval" and args.mode == "all" and args.gate
    args = build_parser().parse_args(["eval", "full", "--prompt", "v1", "--limit", "5"])
    assert args.prompt == "v1" and args.limit == 5
