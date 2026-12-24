import pytest
from conftest import KB_DIR

from rag_evals.chunking import chunk_knowledge_base, load_documents, split_document
from rag_evals.embeddings import HashingEmbedder
from rag_evals.retrieval import load_retriever, reciprocal_rank_fusion, stem, tokenize

# ------------------------------------------------------------------------------ chunking


def test_each_section_becomes_a_chunk_with_its_headings():
    md = "# Pets\n\n## Which pets\nCats are fine.\n\n## Tickets\nA pet ticket costs ₹250.\n"
    chunks = split_document("pets", md)
    assert [(c.id, c.section) for c in chunks] == [("pets#0", "Which pets"), ("pets#1", "Tickets")]
    assert chunks[1].render().startswith("Pets - Tickets")


def test_long_sections_are_split_with_overlap():
    words = " ".join(f"w{i}" for i in range(250))
    chunks = split_document("doc", f"# Doc\n## Long\n{words}", max_words=100, overlap=20)
    assert [len(c.text.split()) for c in chunks] == [100, 100, 90]
    assert chunks[0].text.split()[-20:] == chunks[1].text.split()[:20]  # the overlap


def test_readme_is_not_part_of_the_knowledge_base():
    doc_ids = [doc_id for doc_id, _ in load_documents(KB_DIR)]
    assert "README" not in doc_ids and len(doc_ids) == 12


def test_chunk_ids_are_unique():
    chunks = chunk_knowledge_base(KB_DIR)
    assert len({c.id for c in chunks}) == len(chunks)


# ------------------------------------------------------------------------------ retrieval


def test_plural_folding():
    assert stem("bicycles") == "bicycle"
    assert stem("policies") == "policy"
    assert stem("years") == "year"
    assert stem("bus") == "bus" and stem("class") == "class"
    assert "bicycle" in tokenize("Can I take my bicycles?")


def test_rrf_rewards_items_found_by_both_rankings():
    # 2 is in both lists, so it beats 1 and 3 even though each of them is ranked first once
    assert reciprocal_rank_fusion([[1, 2], [2, 3]]) == [2, 1, 3]
    # an item missing from one ranking falls behind items present in both
    fused = reciprocal_rank_fusion([[7, 8, 9], [8, 7]])
    assert set(fused[:2]) == {7, 8} and fused[2] == 9


def test_bm25_ignores_chunks_with_no_matching_keyword(retriever):
    assert retriever.bm25_ranking("zzzz qqqq") == []
    ranked = retriever.bm25_ranking("bicycle")
    assert retriever.chunks[ranked[0]].doc_id == "luggage"


@pytest.mark.parametrize("mode", ["vector", "bm25", "hybrid"])
def test_search_returns_k_ranked_results(retriever, mode):
    results = retriever.search("refund if I cancel my ticket", k=3, mode=mode)
    assert [r.rank for r in results] == [1, 2, 3]
    assert results[0].chunk.doc_id == "cancellation-and-refunds"


def test_unknown_mode_is_rejected(retriever):
    with pytest.raises(ValueError):
        retriever.search("x", mode="magic")


def test_index_cache_is_reused_and_rebuilt_when_documents_change(tmp_path):
    kb = tmp_path / "kb"
    kb.mkdir()
    (kb / "a.md").write_text("# A\n## One\nCats travel in carriers.\n", encoding="utf-8")
    cache = tmp_path / "cache"

    first = load_retriever(kb, HashingEmbedder(), cache)
    assert len(list(cache.glob("index-*.npz"))) == 1
    again = load_retriever(kb, HashingEmbedder(), cache)
    assert [c.id for c in again.chunks] == [c.id for c in first.chunks]

    (kb / "b.md").write_text("# B\n## Two\nDogs too.\n", encoding="utf-8")
    rebuilt = load_retriever(kb, HashingEmbedder(), cache)
    assert len(rebuilt.chunks) == 2
    assert len(list(cache.glob("index-*.npz"))) == 1  # the stale index was removed
