
import pytest

from backend.services.document_processor import process_document
from backend.services.text_chunker import chunk_text


def test_document_extraction(tmp_path):
    file = tmp_path / "sample.txt"
    file.write_text(
        "Python is used for artificial intelligence.",
        encoding="utf-8"
    )

    result = process_document(file)

    assert result["word_count"] == 6
    assert "Python" in result["text"]


def test_text_chunking():
    text = "one two three four five six"

    chunks = chunk_text(
        text,
        chunk_size=3,
        overlap=1
    )

    assert len(chunks) == 3
    assert chunks[0] == "one two three"


def test_empty_text():
    assert chunk_text("") == []


def test_invalid_chunk_size():
    with pytest.raises(ValueError):
        chunk_text("Sample text", chunk_size=0)


def test_unsupported_file(tmp_path):
    file = tmp_path / "sample.csv"
    file.write_text("sample data", encoding="utf-8")

    with pytest.raises(ValueError):
        process_document(file)


def test_empty_document(tmp_path):
    file = tmp_path / "empty.txt"
    file.write_text("", encoding="utf-8")

    with pytest.raises(ValueError):
        process_document(file)
