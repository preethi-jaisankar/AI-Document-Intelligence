# AI Document Intelligence & Research Assistant

A local AI-powered document intelligence system that enables users to extract, search, summarize and analyze document content using Retrieval-Augmented Generation (RAG), semantic retrieval and local language models.

## Project Overview

Traditional document search relies heavily on exact keyword matching, making it difficult to retrieve relevant information from large documents.

This project combines natural language processing, vector similarity search and generative AI to provide context-aware document analysis with traceable source references.

The application uses a modular architecture with a FastAPI backend, Streamlit frontend, persistent FAISS vector storage and local LLM inference through Ollama.

## Key Features

### Document Intelligence

- PDF upload and automatic text extraction
- Text preprocessing and overlapping text chunking
- Page-level source metadata
- Duplicate document detection
- Persistent document and embedding storage
- Document library and text preview
- Document statistics dashboard

### Artificial Intelligence

- Retrieval-Augmented Generation (RAG)
- Semantic search using sentence embeddings
- FAISS vector similarity search
- Local question answering using Qwen 2.5
- AI-powered document summarization
- Retrieved source references and similarity scores
- Session-based conversation history

### Additional Implemented Modules

- DOCX and TXT document processing
- OCR-based scanned PDF and image processing
- Hybrid semantic and keyword retrieval
- Evidence-aware question answering
- Document comparison
- Contradiction detection
- Document-level retrieval filtering
- Unsupported-question abstention

These additional modules have separate implementations and regression tests. Their integration into the current Docker-based application interface remains ongoing.

### Software Engineering

- REST API architecture
- Modular Python services
- Frontend and backend separation
- Docker containerization
- Docker Compose orchestration
- Persistent storage and model caching
- Environment-based networking configuration
- Automated regression testing
- API documentation through Swagger UI

## Technology Stack

| Component | Technology |
|---|---|
| Programming Language | Python |
| Container Runtime | Python 3.11 |
| Backend Framework | FastAPI |
| Frontend Framework | Streamlit |
| Embedding Model | all-MiniLM-L6-v2 |
| Vector Database | FAISS |
| Primary Language Model | Qwen 2.5:1.5B |
| Local LLM Runtime | Ollama |
| Earlier LLM Implementation | FLAN-T5-small |
| Deep Learning | PyTorch |
| NLP | Sentence Transformers |
| PDF Processing | PyMuPDF |
| Word Processing | python-docx |
| OCR | Tesseract, pytesseract |
| Image Processing | Pillow |
| Numerical Computing | NumPy |
| Data Processing | Pandas |
| Testing | Pytest |
| Containerization | Docker |
| Container Orchestration | Docker Compose |
| Version Control | Git and GitHub |

## System Architecture

```mermaid
flowchart TD
    U[User Browser] --> F[Streamlit Frontend]
    F --> A[FastAPI Backend]
    A --> P[PDF Processing]
    P --> C[Text Cleaning and Chunking]
    C --> E[Sentence Transformer Embeddings]
    E --> V[FAISS Vector Database]
    A --> R[Semantic Retrieval]
    V --> R
    R --> G[RAG Pipeline]
    G --> L[Ollama - Qwen 2.5]
    L --> A
    A --> S[Persistent Document Storage]
```

## RAG Pipeline

1. Upload and validate a PDF document.
2. Extract readable text and page metadata.
3. Divide text into overlapping chunks.
4. Generate normalized 384-dimensional sentence embeddings.
5. Store embeddings in the FAISS vector index.
6. Convert user questions into query embeddings.
7. Retrieve relevant document passages.
8. Construct a context-aware language model prompt.
9. Generate an answer using the local language model.
10. Return the answer with retrieved source references.

## Docker Deployment Architecture

```mermaid
flowchart TD
    U[Browser - Port 8501]

    subgraph Docker
        F[Streamlit Container]
        B[FastAPI Container - Port 8000]
        D[Persistent Document Storage]
        M[Embedding Model Cache]

        F --> B
        B --> D
        B --> M
    end

    subgraph Windows Host
        O[Ollama - Port 11434]
        Q[Qwen 2.5:1.5B]
        O --> Q
    end

    U --> F
    B --> O
```

The frontend and backend run in separate Docker containers. Ollama runs natively on the host machine to reduce resource overhead.

Document data is preserved using a bind mount, while downloaded embedding