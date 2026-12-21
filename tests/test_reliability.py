from threading import RLock
from types import SimpleNamespace
import pytest
from backend.services.reliable_qa import ReliableQA, exact_excerpt
from backend.services.hybrid_search import HybridSearchEngine
from backend.services.document_contradiction_analyzer import DocumentContradictionAnalyzer

def record(name, text, score=0.85):
    return {"filename": name, "page": 1, "text": text, "score": score}

class Store:
    def __init__(self, records):
        self.records = records
        self.lock = RLock()
        self.index = SimpleNamespace(ntotal=len(records)) if records else None
    def list_documents(self):
        return sorted({r["filename"] for r in self.records})
    def search(self, q, top_k):
        return self.records[:top_k]

@pytest.fixture
def qa():
    return ReliableQA(Store([
        record("policy_2025.txt", "Minimum CGPA requirement is 7.0."),
        record("policy_2026.txt", "Minimum CGPA requirement is 8.0."),
    ]), lambda question, evidence: evidence.split()[-1].rstrip("."))

def test_selected_document(qa):
    result = qa.answer("What is the minimum CGPA?", filenames=["policy_2026.txt"])
    assert result["answer"] == "8.0"
    assert {s["filename"] for s in result["sources"]} == {"policy_2026.txt"}

def test_unknown_document(qa):
    with pytest.raises(ValueError):
        qa.answer("CGPA?", filenames=["missing.pdf"])

def test_unsupported_question(qa):
    result = qa.answer("How much is the internship salary?")
    assert result["answer_status"] == "insufficient_evidence"
    assert not result["sources"]

def test_version_filter(qa):
    result = qa.answer("What is the minimum CGPA in 2025?")
    assert result["answer"] == "7.0"

def test_answers_separated(qa):
    result = qa.answer("What is the minimum CGPA?")
    assert {a["answer"] for a in result["document_answers"]} == {"7.0", "8.0"}
    assert len(result["sources"]) == 2

def test_unsupported_generation_falls_back(qa):
    qa.generator = lambda q, e: "9.5"
    result = qa.answer("Minimum CGPA?", filenames=["policy_2026.txt"])
    assert result["answer_status"] == "evidence_excerpt"
    assert result["answer"] == "Minimum CGPA requirement is 8.0."

def test_empty_store():
    store = Store([])
    assert HybridSearchEngine(store).search("CGPA") == []
    assert ReliableQA(store, lambda q, e: "bad").answer("CGPA")["sources"] == []

def test_exact_excerpt():
    assert exact_excerpt("8.0", "Minimum CGPA is 8.0.")
    assert not exact_excerpt("8", "Minimum CGPA is 8.0.")
    assert not exact_excerpt("Python", "Pythonic tools")

def comparison(name_a, a, name_b, b):
    return {"comparison": [{"filename": name_a, "evidence": [record(name_a, a)]},
                           {"filename": name_b, "evidence": [record(name_b, b)]}]}

def test_different_topics_filtered(monkeypatch):
    analyzer = DocumentContradictionAnalyzer()
    monkeypatch.setattr(analyzer.detector, "analyze", lambda *args: pytest.fail("NLI should not run"))
    result = analyzer.analyze(comparison("a.txt", "Employees must wear ID cards.",
                                        "b.txt", "Employees receive a laptop."))
    assert result["pairs_filtered"] == 1

def test_version_mismatch_skipped(monkeypatch):
    analyzer = DocumentContradictionAnalyzer()
    monkeypatch.setattr(analyzer.detector, "analyze", lambda *args: pytest.fail("NLI should not run"))
    result = analyzer.analyze(comparison("policy_2025.txt", "Minimum CGPA requirement is 7.0.",
                                        "policy_2026.txt", "Minimum CGPA requirement is 8.0."))
    assert result["scope_skipped"] == 1

def test_same_topic_nli(monkeypatch):
    analyzer = DocumentContradictionAnalyzer()
    monkeypatch.setattr(analyzer.detector, "analyze", lambda a, b: {
        "relationship": "contradiction", "model_score": .95,
        "statement_a": a, "statement_b": b})
    result = analyzer.analyze(comparison("a.txt", "Employees can work remotely.",
                                        "b.txt", "Employees cannot work remotely."))
    assert result["potential_contradictions"] == 1
