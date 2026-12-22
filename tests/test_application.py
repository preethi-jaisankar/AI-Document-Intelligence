
# AI Document Intelligence Assistant
# Automated Testing Suite

import pytest
import numpy as np
import faiss
import pymupdf

from fastapi.testclient import TestClient
from backend import main as engine
from backend.api import app


# ================= TEST CONFIGURATION =================

@pytest.fixture
def client(monkeypatch, tmp_path):

    # Use temporary storage to protect real documents.
    monkeypatch.setattr(
        engine, "METADATA_FILE",
        tmp_path / "documents.json"
    )

    monkeypatch.setattr(
        engine, "EMBEDDINGS_FILE",
        tmp_path / "embeddings.npy"
    )

    monkeypatch.setattr(
        engine, "INDEX_FILE",
        tmp_path / "vector_index.faiss"
    )

    monkeypatch.setattr(engine, "documents", {})
    monkeypatch.setattr(engine, "chunk_metadata", [])

    monkeypatch.setattr(
        engine,
        "all_embeddings",
        np.empty((0, 384), dtype=np.float32)
    )

    monkeypatch.setattr(
        engine,
        "index",
        faiss.IndexFlatIP(384)
    )

    with TestClient(app) as test_client:
        yield test_client


# ================= MOCK EMBEDDING MODEL =================

class FakeEmbeddingModel:

    def encode(self, texts, **kwargs):

        if isinstance(texts, str):
            texts = [texts]

        vectors = np.zeros(
            (len(texts), 384),
            dtype=np.float32
        )

        vectors[:, 0] = 1.0

        return vectors


@pytest.fixture
def sample_pdf():

    with pymupdf.open() as pdf:

        page = pdf.new_page()

        page.insert_text(
            (50, 50),
            "The students are aged 25 to 35 years."
        )

        return pdf.tobytes()


@pytest.fixture
def uploaded_document(
    client, monkeypatch, sample_pdf
):

    monkeypatch.setattr(
        engine,
        "load_model",
        lambda: FakeEmbeddingModel()
    )

    response = client.post(
        "/upload",
        files={
            "file": (
                "sample.pdf",
                sample_pdf,
                "application/pdf"
            )
        }
    )

    assert response.status_code == 200

    return response.json()


# ================= TEXT PROCESSING TESTS =================

def test_clean_text():

    text = "Hello   World\n\nPython"

    result = engine.clean_text(text)

    assert result == "Hello World Python"


def test_empty_text():

    assert engine.clean_text("   \n") == ""


def test_create_chunks():

    text = "one two three four five six seven"

    chunks = engine.create_chunks(
        text,
        chunk_size=4,
        overlap=1
    )

    assert chunks == [
        "one two three four",
        "four five six seven"
    ]


def test_empty_chunks():

    assert engine.create_chunks("") == []


def test_chunk_overlap():

    chunks = engine.create_chunks(
        "one two three four five six",
        chunk_size=3,
        overlap=1
    )

    assert chunks[0].split()[-1] == (
        chunks[1].split()[0]
    )


# ================= FILE HASH TESTS =================

def test_duplicate_file_hash(tmp_path):

    file1 = tmp_path / "first.pdf"
    file2 = tmp_path / "second.pdf"

    file1.write_bytes(b"same content")
    file2.write_bytes(b"same content")

    assert engine.get_file_id(file1) == (
        engine.get_file_id(file2)
    )


def test_different_file_hash(tmp_path):

    file1 = tmp_path / "first.pdf"
    file2 = tmp_path / "second.pdf"

    file1.write_bytes(b"first content")
    file2.write_bytes(b"second content")

    assert engine.get_file_id(file1) != (
        engine.get_file_id(file2)
    )


# ================= FAISS TESTS =================

def test_faiss_vector_search():

    vector_index = faiss.IndexFlatIP(3)

    vectors = np.array([
        [1, 0, 0],
        [0, 1, 0],
        [0, 0, 1]
    ], dtype=np.float32)

    vector_index.add(vectors)

    query = np.array([
        [1, 0, 0]
    ], dtype=np.float32)

    scores, indices = vector_index.search(
        query, 1
    )

    assert indices[0][0] == 0
    assert scores[0][0] == pytest.approx(1.0)


# ================= API TESTS =================

def test_home_endpoint(client):

    response = client.get("/")

    assert response.status_code == 200
    assert response.json()["status"] == "running"


def test_health_endpoint(client):

    response = client.get("/health")

    assert response.status_code == 200
    assert response.json()["status"] == "healthy"


def test_documents_endpoint(client):

    response = client.get("/documents")

    assert response.status_code == 200
    assert response.json()["total_documents"] == 0


def test_missing_document(client):

    response = client.get(
        "/documents/nonexistent-id"
    )

    assert response.status_code == 404


def test_empty_question(client):

    response = client.post(
        "/ask",
        json={"question": ""}
    )

    assert response.status_code == 422


def test_whitespace_question(client):

    response = client.post(
        "/ask",
        json={"question": "   "}
    )

    assert response.status_code == 400


def test_invalid_file_upload(client):

    response = client.post(
        "/upload",
        files={
            "file": (
                "sample.txt",
                b"Invalid file",
                "text/plain"
            )
        }
    )

    assert response.status_code == 400


def test_question_without_documents(client):

    response = client.post(
        "/ask",
        json={"question": "What is AI?"}
    )

    assert response.status_code == 400


def test_missing_summary_document(client):

    response = client.post(
        "/summarize",
        json={"document_id": "invalid-id"}
    )

    assert response.status_code == 404


# ================= INTEGRATION TESTS =================

def test_pdf_upload(uploaded_document):

    assert uploaded_document["pages"] == 1
    assert uploaded_document["chunks"] == 1
    assert uploaded_document["words"] > 0


def test_duplicate_upload(
    client, uploaded_document, sample_pdf
):

    response = client.post(
        "/upload",
        files={
            "file": (
                "sample.pdf",
                sample_pdf,
                "application/pdf"
            )
        }
    )

    assert response.status_code == 200

    assert response.json()["message"] == (
        "Document already exists."
    )


def test_document_preview(
    client, uploaded_document
):

    document_id = uploaded_document["document_id"]

    response = client.get(
        f"/documents/{document_id}"
    )

    assert response.status_code == 200
    assert "25 to 35" in response.json()["text"]


def test_semantic_search(
    client, uploaded_document
):

    response = client.post(
        "/search",
        json={"question": "Student age range"}
    )

    assert response.status_code == 200

    results = response.json()["results"]

    assert len(results) == 1
    assert results[0]["page"] == 1


def test_rag_question_answering(
    client, uploaded_document, monkeypatch
):

    monkeypatch.setattr(
        engine,
        "generate_ai_response",
        lambda *args: (
            "The students are aged 25 to 35 years. [1]"
        )
    )

    response = client.post(
        "/ask",
        json={
            "question": "What is the age range?"
        }
    )

    assert response.status_code == 200

    result = response.json()

    assert "25 to 35" in result["answer"]
    assert result["sources"][0]["page"] == 1
    assert result["sources"][0]["cited"] is True
    assert result["invalid_citations"] == []


def test_invalid_citation_detection(
    client, uploaded_document, monkeypatch
):

    monkeypatch.setattr(
        engine,
        "generate_ai_response",
        lambda *args: "An answer with invalid source [99]"
    )

    response = client.post(
        "/ask",
        json={"question": "Student ages"}
    )

    assert response.status_code == 200
    assert response.json()["invalid_citations"] == [99]


def test_document_summarization(
    client, uploaded_document, monkeypatch
):

    monkeypatch.setattr(
        engine,
        "generate_ai_response",
        lambda *args: (
            "The document describes student ages."
        )
    )

    response = client.post(
        "/summarize",
        json={
            "document_id":
                uploaded_document["document_id"]
        }
    )

    assert response.status_code == 200

    assert "student ages" in (
        response.json()["summary"]
    )


def test_persistent_storage(
    client, uploaded_document
):

    assert engine.METADATA_FILE.exists()
    assert engine.EMBEDDINGS_FILE.exists()
    assert engine.INDEX_FILE.exists()

    engine.documents = {}
    engine.chunk_metadata = []

    engine.index = faiss.IndexFlatIP(384)

    engine.load_data()

    assert len(engine.documents) == 1
    assert engine.index.ntotal == 1
