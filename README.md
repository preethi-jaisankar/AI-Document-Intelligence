
# AI Document Intelligence Assistant

An AI-powered document analysis and question-answering
application built using Retrieval-Augmented Generation (RAG).

## Overview

The application allows users to upload documents, perform
semantic searches, and generate context-based answers
with document source references using a local language model.

## Features

- PDF, DOCX and TXT document support
- Automatic text extraction and preprocessing
- Text chunking with overlapping context
- Semantic search using sentence embeddings
- FAISS vector database
- Persistent vector storage
- AI-generated answers using FLAN-T5
- Document source references and page numbers
- Interactive Streamlit chatbot interface
- Document statistics dashboard
- Session-based chat history
- Automated unit tests

## Technology Stack

| Component | Technology |
|-----------|------------|
| Language | Python 3.11 |
| Backend | FastAPI |
| Frontend | Streamlit |
| Embeddings | all-MiniLM-L6-v2 |
| Vector Database | FAISS |
| Language Model | Google FLAN-T5-small |
| PDF Processing | PyMuPDF |
| Word Processing | python-docx |
| Deep Learning | PyTorch |
| Testing | Pytest |

## System Architecture

User Upload
    -> Document Processing
    -> Text Chunking
    -> Sentence Embeddings
    -> FAISS Vector Storage

User Question
    -> Query Embedding
    -> Semantic Retrieval
    -> Context Extraction
    -> FLAN-T5 Language Model
    -> Generated Answer with Sources

## Project Structure

    AI-Document-Intelligence/
    â”œâ”€â”€ backend/
    â”‚   â”œâ”€â”€ main.py
    â”‚   â”œâ”€â”€ embeddings.py
    â”‚   â”œâ”€â”€ rag_pipeline.py
    â”‚   â””â”€â”€ services/
    â”‚       â”œâ”€â”€ document_processor.py
    â”‚       â”œâ”€â”€ text_chunker.py
    â”‚       â”œâ”€â”€ vector_store.py
    â”‚       â””â”€â”€ llm_service.py
    â”œâ”€â”€ frontend/
    â”‚   â””â”€â”€ app.py
    â”œâ”€â”€ data/
    â”‚   â”œâ”€â”€ uploads/
    â”‚   â””â”€â”€ vector_store/
    â”œâ”€â”€ tests/
    â”‚   â””â”€â”€ test_document.py
    â”œâ”€â”€ requirements.txt
    â”œâ”€â”€ .gitignore
    â””â”€â”€ README.md

## Installation

Create a Python 3.11 virtual environment:

    py -3.11 -m venv .venv311

Install dependencies:

    .\.venv311\Scripts\python.exe -m pip install -r requirements.txt

## Running the Application

Start the FastAPI backend:

    .\.venv311\Scripts\python.exe -m uvicorn backend.main:app --host 127.0.0.1 --port 8002

Open another terminal and start Streamlit:

    .\.venv311\Scripts\python.exe -m streamlit run frontend/app.py --server.port 8501

Frontend:
http://localhost:8501

API Documentation:
http://127.0.0.1:8002/docs

## API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| GET | / | API information |
| GET | /health | Health check |
| POST | /upload | Upload and index documents |
| POST | /search | Semantic document search |
| POST | /ask | AI question answering |
| GET | /statistics | Document statistics |

## Running Tests

    .\.venv311\Scripts\python.exe -m pytest tests/ -v

## Example

Question:
Which programming language is used for AI?

Answer:
Python

Source:
sample.pdf, Page 1

## Limitations

- Scanned PDFs require OCR, which is not implemented.
- Small language models may generate incorrect answers.
- Backend upload limit is 20 MB per file.
- Designed as a local, single-user prototype.
- Internet access is required for initial model downloads.
- Retrieved sources are not guaranteed to support every answer.
- Persistent storage is not crash-safe.

## Future Enhancements

- OCR support for scanned documents
- Advanced language model integration
- User authentication
- Document management and deletion
- Docker containerization
- Cloud deployment
- Improved answer validation

## Author

Preethi J

M.Tech - Software Engineering

Developed as an AI and Software Engineering
portfolio project.


## OCR-Powered Document Processing

The application supports automatic optical character
recognition using Tesseract OCR.

### Supported Document Formats

- Digital PDF documents
- Scanned PDF documents
- Microsoft Word documents (DOCX)
- Plain text documents (TXT)
- PNG images
- JPG and JPEG images

### OCR Features

- Automatic native PDF text extraction
- Page-level OCR fallback
- Image grayscale conversion
- Automatic contrast enhancement
- Image orientation correction
- Page-level source references
- Integration with hybrid retrieval and RAG

### OCR System Requirements

Install Tesseract OCR separately before processing
scanned documents or images.

Windows installation:

    winget install --id UB-Mannheim.TesseractOCR --exact

Linux (Ubuntu/Debian):

    sudo apt-get install tesseract-ocr tesseract-ocr-eng

The application automatically detects Tesseract through
the system PATH or its default Windows installation path.

A custom executable path can be configured through
the TESSERACT_CMD environment variable.

English OCR is supported by default.

OCR accuracy depends on document quality, resolution,
language and layout. Mixed text-and-image PDF pages
and handwritten documents are not fully supported.

## Evidence-aware document Q&A

The Document Q&A workspace supports optional filename selection. Hybrid retrieval
ranks candidates independently within each document, then applies heuristic semantic
similarity and sentence-level keyword coverage checks. Explicit year mismatches
are filtered when detectable. A generated answer must occur as a token sequence in
the evidence; otherwise an evidence excerpt is returned. Queries without matching
evidence receive an insufficient-evidence message. Multiple documents are reported
separately rather than combined into one answer.

The comparison workspace skips unrelated sentence pairs using lexical overlap
and pairs with disjoint explicit years before natural language inference.
These are heuristic safeguards, not factual verification or calibrated accuracy.
They may miss relevant paraphrases or contradictions; human review is required.
Filenames identify documents, so use unique names for distinct document versions.
The current application is a local single-user demonstration, not an access-controlled service.

Run the regression suite with Python 3.11:

    python -m pytest tests -v

## Performance Evaluation

The system was evaluated using eight synthetic
documents and fourteen benchmark questions.

| Metric | Result |
|---|---:|
| Recall@3 | 100% |
| Hit@3 | 100% |
| MRR@3 | 0.95 |
| Exact Match Accuracy | 90% |
| Unsupported Question Abstention | 100% |
| False Abstention Rate | 10% |
| Document Scope Compliance | 100% |
| Mean QA Latency | 964.81 ms |

### Retrieval Comparison

| Method | Recall@3 | MRR@3 | Mean Latency |
|---|---:|---:|---:|
| Semantic Search | 100% | 0.95 | 147.62 ms |
| Hybrid Search | 100% | 0.95 | 76.51 ms |

### Reproduce the Evaluation

    python evaluation/benchmark.py

Detailed results are available in evaluation/results.json.

### Evaluation Limitations

This benchmark uses a small synthetic dataset.
Results do not establish production-level accuracy.
Latency depends on hardware, caching and model warm-up.
Conservative relevance filtering may reject valid questions.

