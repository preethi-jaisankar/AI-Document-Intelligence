AI DOCUMENT INTELLIGENCE AND RESEARCH ASSISTANT

Developer: Preethi J

Degree: M.Tech Software Engineering

Project Name: DocIntel AI

Programming Language: Python

Domain: Artificial Intelligence, Natural Language Processing and Software Engineering




1. INTRODUCTION

DocIntel AI is a document intelligence application developed to simplify the process of extracting, searching and understanding information from documents.

The application allows users to upload PDF documents, ask questions, retrieve relevant information and generate document summaries using a locally hosted language model.

The project integrates document processing, semantic search, vector storage, Retrieval-Augmented Generation, REST APIs and an interactive web interface.


2. PROBLEM STATEMENT

Extracting specific information from lengthy documents can be time-consuming. Traditional keyword-based search may fail when a question and its corresponding answer use different words to describe the same concept.

For example, a document may contain information about annual leave, while a user searches for vacation allowance.

This project addresses that problem by retrieving information based on semantic similarity and generating answers using relevant document content.


3. OBJECTIVES

Extract and process text from PDF documents.

Divide lengthy documents into manageable text chunks.

Convert document content into numerical embeddings.

Retrieve relevant information using semantic similarity.

Generate document-based answers and summaries.

Provide document names and page references.

Maintain persistent document and vector storage.

Develop an interactive frontend and REST API backend.

Validate application functionality through automated testing.

Containerize the application using Docker.


4. REAL-WORLD APPLICATIONS

Academic research and literature review.

Educational document analysis.

Company policy and employee handbook search.

Technical documentation analysis.

Business report summarization.

Document-based knowledge assistance.

Information retrieval from lengthy PDF documents.


5. TECHNOLOGY STACK

Programming Language: Python

Frontend: Streamlit

Backend: FastAPI

API Server: Uvicorn

PDF Processing: PyMuPDF

Embedding Framework: Sentence Transformers

Embedding Model: all-MiniLM-L6-v2

Vector Search: FAISS

Language Model: Qwen2.5:1.5b

Local AI Runtime: Ollama

Numerical Computing: NumPy

Deep Learning Framework: PyTorch

Data Storage: JSON and NumPy

OCR: Tesseract and pytesseract

Automated Testing: Pytest

API Testing: Swagger UI

Containerization: Docker

Multi-Container Management: Docker Compose

Version Control: Git

Repository Hosting: GitHub

Development Environment: Visual Studio Code


6. SYSTEM ARCHITECTURE

The application follows a separated frontend and backend architecture.

The user interacts with the Streamlit frontend. The frontend communicates with the FastAPI backend through HTTP requests.

The backend processes uploaded documents, extracts text, creates text chunks and generates sentence embeddings.

These embeddings are indexed using FAISS for efficient information retrieval.

When a user submits a question, the relevant document passages are retrieved and provided to the Qwen language model through Ollama.

The generated answer and corresponding source information are displayed through the frontend.


7. DOCUMENT PROCESSING

PyMuPDF is used to extract readable text from uploaded PDF documents.

The application processes the document page by page and preserves page information.

Extracted text is cleaned before being divided into smaller segments.

SHA-256 hashing is used to identify duplicate documents and prevent repeated indexing of identical files.


8. TEXT CHUNKING

Large documents are divided into smaller text segments known as chunks.

The main processing pipeline uses chunks of up to 150 words with an overlap of 30 words.

Overlapping chunks help preserve contextual information between consecutive text segments.

Each chunk is associated with its document name, document identifier, page number and extracted text.


9. SENTENCE EMBEDDINGS

Sentence embeddings are numerical representations of text that capture semantic information.

The application uses the pretrained all-MiniLM-L6-v2 embedding model.

This model generates a vector containing 384 numerical dimensions for each text chunk.

These vectors allow the system to compare the meaning of user questions with document content instead of relying entirely on exact keyword matches.


10. FAISS VECTOR SEARCH

FAISS is used to index and retrieve document embeddings.

The application uses normalized vectors and an IndexFlatIP index to perform similarity-based retrieval.

When a user submits a question, the question is converted into an embedding and compared with the stored document embeddings.

The most relevant passages are then retrieved.

Similarity scores represent the relationship between vectors and should not be interpreted as answer accuracy.


11. RETRIEVAL-AUGMENTED GENERATION

Retrieval-Augmented Generation, commonly referred to as RAG, combines information retrieval with language model generation.

The system first retrieves relevant information from the indexed documents.

The retrieved information is combined with the user's question and provided to the language model.

The model generates an answer based on the supplied context.

Document source information is also returned to help the user review the supporting evidence.

This approach reduces dependence on the language model's pretrained knowledge alone.


12. LOCAL LANGUAGE MODEL

The application uses the Qwen2.5:1.5b language model through Ollama.

Ollama enables language models to run locally without requiring a paid external language model API.

The model is responsible for generating answers and document summaries.

Both the embedding model and language model are pretrained. This project focuses on integrating these models into a functional document intelligence application rather than training them from scratch.


13. DOCUMENT SUMMARIZATION

The summarization feature generates condensed versions of uploaded documents.

The application processes document text and provides relevant content to the language model.

For larger documents, summaries can be generated from groups of text chunks and combined.

This feature helps users understand the main information contained within lengthy documents.


14. USER INTERFACE

The frontend is developed using Streamlit.

The main application contains the following workspaces.

Dashboard

Upload PDF

Document Library

AI Chat

AI Summarization

Semantic Search

About Project

The interface communicates with the FastAPI backend and displays document information, generated answers, summaries and retrieved passages.


15. BACKEND DEVELOPMENT

FastAPI is used to develop the backend REST API.

Uvicorn runs the backend server.

The backend manages document uploads, document processing, semantic search, question answering, summarization and persistent storage.

Swagger UI is used to test the API endpoints independently of the frontend.


16. API ENDPOINTS

GET /
Returns application information.

GET /health
Returns backend status information.

GET /documents
Returns the list of indexed documents.

GET /documents/{document_id}
Returns information about a selected document.

POST /upload
Uploads and processes PDF documents.

POST /search
Retrieves relevant document passages.

POST /ask
Generates document-based answers.

POST /summarize
Generates a summary of a selected document.


17. EXAMPLE WORKFLOW

Consider a company policy document containing the following information.

Employees receive 25 days of annual leave each year.

The user uploads the document and asks how much vacation an employee receives.

The application extracts the document text, generates embeddings and stores them using FAISS.

The user question is converted into an embedding and compared with the indexed document content.

The relevant passage is retrieved and provided to the language model.

An expected answer is that employees receive 25 days of annual leave each year.

The corresponding document name and page reference are provided as supporting evidence.

This example demonstrates how semantic search can retrieve information even when different words are used to describe the same concept.


18. PROJECT FILES AND RESPONSIBILITIES

BACKEND

main.py

Contains the main document processing, retrieval and answer generation functionality.

api.py

Contains the FastAPI endpoints and backend application configuration.

embeddings.py

Contains the earlier sentence embedding implementation.

rag_pipeline.py

Contains the earlier retrieval and generation pipeline.

BACKEND SERVICES

document_processor.py

Handles document text extraction.

text_chunker.py

Divides extracted text into smaller segments.

vector_store.py

Manages vector storage and retrieval.

llm_service.py

Supports language model integration.

ocr_service.py

Provides optical character recognition functionality.

scanned_pdf_processor.py

Supports scanned document processing.

hybrid_search.py

Combines keyword-based and semantic retrieval.

reliable_qa.py

Provides evidence-aware question answering functionality.

document_comparator.py

Supports document comparison.

difference_analyzer.py

Identifies differences between document contents.

contradiction_detector.py

Identifies potentially contradictory statements.

document_contradiction_analyzer.py

Coordinates document-level contradiction analysis.

FRONTEND

app.py

Contains the main Streamlit user interface.

comparison_dashboard.py

Contains the separate document comparison interface.

hybrid_search_dashboard.py

Contains the separate hybrid search interface.

CONFIGURATION FILES

requirements.txt

Records Python dependencies.

requirements-docker.txt

Defines dependencies for the Docker environment.

Dockerfile.backend

Defines the backend Docker image.

Dockerfile.frontend

Defines the frontend Docker image.

docker-compose.yml

Manages communication and configuration between containers.

.gitignore

Excludes selected local and generated files from version control.

.dockerignore

Excludes unnecessary files from the Docker build.

README.md

Provides an overview of the project.

PROJECT_DOCUMENTATION.txt

Provides detailed technical documentation.

The additional OCR, document comparison and hybrid search modules are implemented and tested separately. Full integration into the main application remains future work.


19. SOFTWARE AND INSTALLATION REQUIREMENTS

Python 3.11

Python 3.14

Visual Studio Code

Git

Docker Desktop

Docker Compose

Windows Subsystem for Linux 2

Ollama

Qwen2.5:1.5b language model

Tesseract OCR

The required Python libraries are recorded in the project dependency files.

The Docker containers use Python 3.11. The latest local regression tests were executed using Python 3.14.11.


20. PERSISTENT DATA STORAGE

The application stores extracted document content, document metadata and embeddings locally.

documents.json stores document information and associated text.

embeddings.npy stores numerical embedding vectors.

vector_index.faiss stores the FAISS vector index.

Persistent storage allows previously indexed documents to be loaded when the application is restarted.

Private documents and generated data are excluded from the public repository.


21. AUTOMATED TESTING

Pytest is used to validate application functionality and individual processing modules.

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

The regression tests validate the tested software functionality. Passing all tests does not mean that every AI-generated answer is guaranteed to be correct.


22. DOCKER CONTAINERIZATION

Docker is used to package the frontend and backend into separate containers.

Docker Compose manages container networking, environment configuration and persistent storage.

The frontend communicates with the backend through the Docker network.

The backend communicates with Ollama running on the host machine.

Persistent storage allows document information and downloaded embedding models to be retained between container restarts.


23. RUNNING THE APPLICATION

Install Docker Desktop and Ollama.

Download the required language model using the following command.

ollama pull qwen2.5:1.5b

Open the project directory in the terminal.

Build and start the application.

docker compose up -d --build

Check the running containers.

docker compose ps

Access the frontend using:

http://localhost:8501

Access the backend API documentation using:

http://localhost:8000/docs

Stop the application using:

docker compose down


24. DEVELOPMENT CHALLENGES

Managing multiple Python versions and virtual environments.

Installing compatible Python dependencies.

Integrating the local language model.

Resolving Docker Desktop and WSL initialization issues.

Establishing communication between frontend and backend containers.

Handling frontend encoding and formatting issues.

Maintaining persistent document storage.

Managing invalid inputs and duplicate documents.

Testing individual application components.

These challenges provided practical experience in debugging, environment configuration and software integration.


25. CURRENT LIMITATIONS

The language model may generate incorrect or unsupported answers.

Inline citations are not consistently generated.

Semantic similarity does not guarantee factual accuracy.

OCR and document comparison require further integration into the main interface.

The application is currently designed for local use.

User authentication and public cloud hosting are not implemented.


26. FUTURE ENHANCEMENTS

Integrate OCR into the main document upload workflow.

Support additional document formats.

Improve multi-document comparison.

Integrate hybrid semantic and keyword retrieval.

Improve answer validation and citation reliability.

Introduce user authentication and access control.

Implement scalable database storage.

Deploy the application to a cloud platform.

Establish continuous integration and deployment.

Evaluate system performance using larger document collections.


27. LEARNING OUTCOMES

Python programming and software development.

Natural language processing.

Sentence embeddings and vector representations.

Semantic similarity and vector search.

Retrieval-Augmented Generation.

Pretrained language model integration.

REST API development.

Frontend and backend communication.

Persistent data storage.

Software testing and debugging.

Docker containerization.

Git and GitHub version control.

Technical documentation.


28. CONCLUSION

DocIntel AI demonstrates the development of a local document intelligence application that combines document processing, semantic retrieval and language model generation.

The project integrates Python, pretrained AI models, vector search, REST APIs, an interactive frontend, automated testing and containerization.

The current implementation provides a working foundation for further development of document-based knowledge assistants and reliable AI-powered information retrieval systems.


AUTHOR

Preethi J
M.Tech Software Engineering
