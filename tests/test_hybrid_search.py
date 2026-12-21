import pytest

from backend.services.hybrid_search import (
    HybridSearchEngine
)


def sample_documents():

    return [
        {
            "filename": "placement.txt",
            "page": 1,
            "text": "Minimum CGPA requirement is 8.0.",
            "score": 0.8
        },
        {
            "filename": "remote.txt",
            "page": 1,
            "text": "Employees can work remotely.",
            "score": 0.7
        },
        {
            "filename": "attendance.txt",
            "page": 1,
            "text": "Minimum attendance requirement is 85 percent.",
            "score": 0.6
        }
    ]


def test_tokenization():

    engine = HybridSearchEngine(None)

    assert engine.tokenize("Minimum CGPA: 8.0") == [
        "minimum",
        "cgpa",
        "8.0"
    ]


def test_keyword_search():

    engine = HybridSearchEngine(None)

    results = engine.keyword_search(
        "CGPA",
        sample_documents()
    )

    assert len(results) == 1

    assert results[0]["filename"] == "placement.txt"


def test_keyword_no_match():

    engine = HybridSearchEngine(None)

    results = engine.keyword_search(
        "unrelatedkeyword",
        sample_documents()
    )

    assert results == []


def test_empty_corpus():

    engine = HybridSearchEngine(None)

    assert engine.keyword_search("CGPA", []) == []


def test_rank_fusion():

    engine = HybridSearchEngine(None)

    documents = sample_documents()

    semantic_results = [
        documents[1],
        documents[0]
    ]

    keyword_results = [
        {
            **documents[0],
            "bm25_score": 2.0
        }
    ]

    results = engine.reciprocal_rank_fusion(
        semantic_results,
        keyword_results
    )

    assert results[0]["filename"] == "placement.txt"

    assert results[0]["semantic_rank"] == 2

    assert results[0]["keyword_rank"] == 1


def test_empty_query():

    engine = HybridSearchEngine(None)

    with pytest.raises(ValueError):

        engine.search("")


def test_invalid_top_k():

    engine = HybridSearchEngine(None)

    with pytest.raises(ValueError):

        engine.search("CGPA", top_k=0)


def test_complete_hybrid_search():

    class FakeIndex:

        ntotal = 3

    class FakeVectorStore:

        index = FakeIndex()

        def search(self, query, top_k):

            return sample_documents()[:top_k]

    engine = HybridSearchEngine(FakeVectorStore())

    results = engine.search("CGPA", top_k=2)

    assert len(results) == 2

    assert results[0]["filename"] == "placement.txt"

    assert results[0]["hybrid_score"] > 0
