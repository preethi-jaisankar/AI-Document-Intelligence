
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

