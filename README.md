AI DOCUMENT INTELLIGENCE AND RESEARCH ASSISTANT

DocIntel AI is a local document intelligence application that enables users to extract, search, summarize and understand document content using Retrieval-Augmented Generation, semantic retrieval and local language models.


DETAILED PROJECT DOCUMENTATION

https://github.com/preethi-jaisankar/AI-Document-Intelligence/blob/main/PROJECT_DOCUMENTATION.md


1. PROJECT OVERVIEW

Traditional document search relies heavily on exact keyword matching, making it difficult to retrieve relevant information from large documents.

This project combines natural language processing, vector similarity search and generative artificial intelligence to provide document analysis with traceable source references.

The application uses a modular architecture consisting of a FastAPI backend, Streamlit frontend, persistent FAISS vector storage and local language model inference through Ollama.


2. KEY FEATURES

DOCUMENT INTELLIGENCE

PDF upload and automatic text extraction.

Text preprocessing and overlapping text chunking.

Page-level source information.

Duplicate document detection.

Persistent document and embedding storage.

Document library and extracted text preview.

Document statistics dashboard.


ARTIFICIAL INTELLIGENCE

Retrieval-Augmented Generation.

Semantic search using sentence embeddings.

FAISS vector similarity search.

Local question answering using Qwen 2.5.

AI-powered document summarization.

Retrieved source references and similarity scores.

Session-based conversation history.


ADDITIONAL IMPLEMENTED MODULES

DOCX and TXT document processing.

OCR-based scanned PDF and image processing.

Hybrid semantic and keyword retrieval.

Evidence-aware question answering.

Document comparison.

Contradiction detection.

Document-level retrieval filtering.

Unsupported-question abstention.

These additional modules have separate implementations and regression tests. Their integration into the current Docker-based application interface remains ongoing.


SOFTWARE ENGINEERING

REST API architecture.

Modular Python services.

Frontend and backend separation.

Docker containerization.

Docker Compose configuration.

Persistent storage and model caching.

Environment-based networking configuration.

Automated regression testing.

API documentation through Swagger UI.


3. TECHNOLOGY STACK

Programming Language: Python

Container Environment: Python 3.11

Backend Framework: FastAPI

Frontend Framework: Streamlit

Embedding Model: all-MiniLM-L6-v2

Vector Search Library: FAISS

Primary Language Model: Qwen2.5:1.5b

Local Language Model Runtime: Ollama

Earlier Language Model Implementation: FLAN-T5-small

Deep Learning Framework: PyTorch

Natural Language Processing: Sentence Transformers

PDF Processing: PyMuPDF

Word Document Processing: python-docx

Optical Character Recognition: Tesseract and pytesseract

Image Processing: Pillow

Numerical Computing: NumPy

Data Processing: Pandas

Automated Testing: Pytest

Containerization: Docker

Container Management: Docker Compose

Version Control: Git and GitHub

Development Environment: Visual Studio Code


4. SYSTEM ARCHITECTURE

The user interacts with the application through the Streamlit frontend.

The frontend communicates with the FastAPI backend through HTTP requests.

Uploaded PDF documents are processed using PyMuPDF.

The extracted text is cleaned and divided into smaller overlapping chunks.

Sentence Transformers convert these chunks into numerical embeddings.

The embeddings are indexed using FAISS.

When a user submits a question, the application retrieves relevant passages from the indexed documents.

The retrieved information is provided to the Qwen language model through Ollama.

The generated answer and associated source information are returned to the frontend.


5. RETRIEVAL-AUGMENTED GENERATION PIPELINE

Step 1. Upload and validate a PDF document.

Step 2. Extract readable text and page information.

Step 3. Divide extracted text into overlapping chunks.

Step 4. Generate normalized sentence embeddings containing 384 dimensions.

Step 5. Store embeddings in the FAISS vector index.

Step 6. Convert user questions into numerical embeddings.

Step 7. Retrieve relevant document passages using semantic similarity.

Step 8. Construct a language model prompt using the retrieved context.

Step 9. Generate an answer using the local language model.

Step 10. Display the generated answer and retrieved source references.


6. DOCKER DEPLOYMENT ARCHITECTURE

The frontend and backend run in separate Docker containers.

The Streamlit frontend operates on port 8501.

The FastAPI backend operates on port 8000.

Ollama runs on the Windows host and operates on port 11434.

The frontend communicates with the backend through the Docker network.

Document data is preserved using persistent storage, while downloaded embedding models are retained through model caching.

Docker Compose manages the containers, networking configuration and storage.


7. API ENDPOINTS

GET /
Application information.

GET /health
Backend status and document information.

GET /documents
List of indexed documents.

GET /documents/{document_id}
Selected document information.

POST /upload
Upload and process a PDF document.

POST /search
Perform semantic search.

POST /ask
Generate document-based answers.

POST /summarize
Generate document summaries.


8. INSTALLATION AND EXECUTION

Install Docker Desktop and Ollama.

Download the required language model.

ollama pull qwen2.5:1.5b

Clone the project repository.

git clone https://github.com/preethi-jaisankar/AI-Document-Intelligence.git

Navigate to the project directory.

cd AI-Document-Intelligence

Build and start the application.

docker compose up -d --build

Check the running containers.

docker compose ps

Open the frontend.

http://localhost:8501

Open the backend API documentation.

http://localhost:8000/docs

Stop the application.

docker compose down


9. SOFTWARE TESTING

The application was validated using automated regression tests.

Application and API Tests: 25

Document Comparison Tests: 5

Contradiction Detection Tests: 4

Document Processing Tests: 6

Hybrid Search Tests: 8

OCR Tests: 5

OCR Integration Tests: 6

Answer Reliability Tests: 11

Total Tests: 70

Passed Tests: 70

Failed Tests: 0

Latest Recorded Execution Time: 147.39 seconds

These results represent the latest recorded regression test execution. They do not guarantee that all AI-generated answers are correct.


10. PERFORMANCE EVALUATION

An earlier evaluation was conducted using eight synthetic documents and fourteen benchmark questions.

Recall at 3: 100 percent

Hit at 3: 100 percent

Mean Reciprocal Rank at 3: 0.95

Exact Match Accuracy: 90 percent

Unsupported Question Abstention: 100 percent

False Abstention Rate: 10 percent

Document Scope Compliance: 100 percent

Mean Question Answering Latency: 964.81 milliseconds

Detailed benchmark results are available in the evaluation directory.

These results were obtained using an earlier implementation and a small synthetic dataset. Further evaluation of the latest application is required before making broader performance claims.


11. REAL-WORLD APPLICATIONS

Academic research and literature review.

Educational document analysis.

Company policy and handbook search.

Technical documentation assistance.

Business report summarization.

Document-based knowledge management.

Intelligent information retrieval.


12. CURRENT LIMITATIONS

Language model responses may contain incorrect or unsupported information.

Inline citations are not consistently generated.

OCR and comparison modules require further integration into the main interface.

Performance may vary depending on document size and available hardware.

The application currently operates as a local system.

Production authentication and public cloud deployment are not implemented.


13. FUTURE ENHANCEMENTS

Full OCR integration for scanned documents.

Advanced hybrid retrieval and reranking.

Multi-document comparison.

Improved contradiction detection.

Stronger answer and citation validation.

User authentication and access control.

Scalable database integration.

Cloud deployment.

Continuous integration and deployment.

Large-scale performance evaluation.


14. LEARNING OUTCOMES

Python programming.

Artificial intelligence application development.

Natural language processing.

Sentence embeddings.

Vector similarity search.

Retrieval-Augmented Generation.

REST API development.

Frontend and backend integration.

Software testing and debugging.

Docker containerization.

Git and GitHub version control.


15. ABOUT THE PROJECT

DocIntel AI was developed as a software engineering and artificial intelligence portfolio project to explore practical applications of document processing, semantic retrieval and local language models.

The project uses pretrained AI models and focuses on their integration into a functional software application.


DEVELOPER

Preethi J

M.Tech Software Engineering

GitHub: https://github.com/preethi-jaisankar
