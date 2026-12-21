from backend.services.difference_analyzer import DifferenceAnalyzer


def test_extract_cgpa():

    analyzer = DifferenceAnalyzer()

    result = analyzer.extract_attributes(
        "The minimum CGPA required is 7.0."
    )

    assert result["minimum_cgpa"] == "7.0"


def test_extract_backlogs():

    analyzer = DifferenceAnalyzer()

    result = analyzer.extract_attributes(
        "Students must have zero active backlogs."
    )

    assert result["active_backlogs"] == "0"


def test_detect_difference():

    analyzer = DifferenceAnalyzer()

    result = analyzer.analyze({
        "comparison": [
            {
                "filename": "document_a.txt",
                "evidence": [
                    {"text": "The minimum CGPA required is 7.0."}
                ]
            },
            {
                "filename": "document_b.txt",
                "evidence": [
                    {"text": "The minimum CGPA required is 8.0."}
                ]
            }
        ]
    })

    assert result["total_differences"] == 1


def test_detect_similarity():

    analyzer = DifferenceAnalyzer()

    result = analyzer.analyze({
        "comparison": [
            {
                "filename": "document_a.txt",
                "evidence": [
                    {"text": "Students must have zero active backlogs."}
                ]
            },
            {
                "filename": "document_b.txt",
                "evidence": [
                    {"text": "Students must have zero active backlogs."}
                ]
            }
        ]
    })

    assert result["total_similarities"] == 1


def test_missing_evidence():

    analyzer = DifferenceAnalyzer()

    result = analyzer.analyze({
        "comparison": [
            {
                "filename": "document_a.txt",
                "evidence": [{"text": "Artificial intelligence"}]
            },
            {
                "filename": "document_b.txt",
                "evidence": [{"text": "Software engineering"}]
            }
        ]
    })

    assert result["insufficient_evidence"] == 5
