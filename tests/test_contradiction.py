import pytest

from backend.services.contradiction_detector import (
    ContradictionDetector
)

from backend.services.document_contradiction_analyzer import (
    DocumentContradictionAnalyzer
)


def test_empty_statement():

    detector = ContradictionDetector()

    with pytest.raises(ValueError):
        detector.analyze("", "Remote work is permitted.")


def test_sentence_extraction():

    analyzer = DocumentContradictionAnalyzer()

    result = analyzer.extract_sentences([
        {
            "text": (
                "Employees can work remotely. "
                "Employees must wear identification cards."
            ),
            "page": 1
        }
    ])

    assert len(result) == 2
    assert result[0]["page"] == 1


def test_empty_evidence():

    analyzer = DocumentContradictionAnalyzer()

    assert analyzer.extract_sentences([]) == []


def test_contradiction_analysis(monkeypatch):

    analyzer = DocumentContradictionAnalyzer()

    def fake_analyze(a, b):

        return {
            "statement_a": a,
            "statement_b": b,
            "relationship": "contradiction",
            "model_score": 0.95
        }

    monkeypatch.setattr(
        analyzer.detector,
        "analyze",
        fake_analyze
    )

    result = analyzer.analyze({
        "comparison": [
            {
                "filename": "a.txt",
                "evidence": [
                    {"text": "Employees can work remotely."}
                ]
            },
            {
                "filename": "b.txt",
                "evidence": [
                    {"text": "Employees cannot work remotely."}
                ]
            }
        ]
    })

    assert result["pairs_analyzed"] == 1
    assert result["potential_contradictions"] == 1
