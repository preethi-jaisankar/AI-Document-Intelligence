
from pathlib import Path
from uuid import uuid4
import logging

from fastapi import FastAPI, UploadFile, File, HTTPException
from pydantic import BaseModel, Field

from backend.services.document_processor import (
    process_document,
    SUPPORTED_FORMATS
)

from backend.rag_pipeline import (
    index_document,
    retrieve_context,
    get_document_statistics
)


app = FastAPI(
    title="AI Document Intelligence Assistant",
    description="AI-powered document search and analysis",
    version="2.0.0"
)

logger = logging.getLogger(__name__)

UPLOAD_DIR = Path("data/uploads")
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)

MAX_FILE_SIZE = 20 * 1024 * 1024


class QuestionRequest(BaseModel):
    question: str = Field(min_length=1, max_length=2000)
    top_k: int = Field(default=3, ge=1, le=10)
    filenames: list[str] | None = Field(default=None, max_length=20)


@app.get("/")
def home():
    return {
        "message": "AI Document Intelligence API",
        "status": "running"
    }


@app.get("/health")
def health_check():
    return {"status": "healthy"}


@app.post("/upload")
async def upload_document(file: UploadFile = File(...)):
    filename = Path(file.filename or "").name
    extension = Path(filename).suffix.lower()

    if extension not in SUPPORTED_FORMATS:
        raise HTTPException(
            status_code=400,
            detail="Unsupported file format."
        )

    content = await file.read(MAX_FILE_SIZE + 1)

    if len(content) > MAX_FILE_SIZE:
        raise HTTPException(
            status_code=413,
            detail="Maximum file size is 20 MB."
        )

    file_path = UPLOAD_DIR / f"{uuid4().hex}{extension}"

    try:
        file_path.write_bytes(content)

        result = process_document(file_path)
        result["filename"] = filename

        total_chunks = index_document(result)

        return {
            "status": "success",
            "filename": filename,
            "word_count": result["word_count"],
            "character_count": result["character_count"],
            "indexed_chunks": total_chunks,
            "message": "Document processed and indexed successfully."
        }

    except ValueError as e:
        raise HTTPException(
            status_code=422,
            detail=str(e)
        ) from e

    except Exception as e:
        logger.exception("Document processing failed")

        raise HTTPException(
            status_code=500,
            detail="Document processing failed."
        ) from e

    finally:
        file_path.unlink(missing_ok=True)
        await file.close()


@app.post("/search")
def search_documents(request: QuestionRequest):
    question = request.question.strip()

    if not question:
        raise HTTPException(
            status_code=400,
            detail="Question cannot be empty."
        )

    results = retrieve_context(
        question,
        request.top_k
    )

    if not results:
        raise HTTPException(
            status_code=404,
            detail="No indexed documents. Upload a document first."
        )

    return {
        "question": question,
        "results": results
    }


@app.get("/statistics")
def statistics():
    return get_document_statistics()


@app.post("/ask")
def ask_document(request: QuestionRequest):
    from backend.rag_pipeline import answer_question

    question = request.question.strip()

    if not question:
        raise HTTPException(
            status_code=400,
            detail="Question cannot be empty."
        )

    try:
        return answer_question(question, request.top_k, request.filenames)
    except ValueError as error:
        raise HTTPException(status_code=400, detail=str(error)) from error



from pydantic import BaseModel, Field
from backend.rag_pipeline import vector_store
from backend.services.document_comparator import DocumentComparator
from backend.services.difference_analyzer import DifferenceAnalyzer


class ComparisonRequest(BaseModel):

    query: str
    filenames: list[str]
    top_k: int = Field(default=3, ge=1, le=20)


@app.get("/documents")
def list_available_documents():

    documents = vector_store.list_documents()

    return {
        "total_documents": len(documents),
        "documents": documents
    }


@app.post("/compare")
def compare_uploaded_documents(request: ComparisonRequest):

    try:

        comparator = DocumentComparator(vector_store)

        result = comparator.compare_documents(
            query=request.query,
            filenames=request.filenames,
            top_k=request.top_k
        )

        analyzer = DifferenceAnalyzer()

        result["analysis"] = analyzer.analyze(result)

        return result

    except ValueError as error:

        raise HTTPException(
            status_code=400,
            detail=str(error)
        )


from backend.services.document_contradiction_analyzer import (
    DocumentContradictionAnalyzer
)


@app.post("/contradictions")
def detect_document_contradictions(
    request: ComparisonRequest
):

    try:

        comparison = DocumentComparator(
            vector_store
        ).compare_documents(
            query=request.query,
            filenames=request.filenames,
            top_k=request.top_k
        )

        analyzer = DocumentContradictionAnalyzer()

        return analyzer.analyze(comparison)

    except ValueError as error:

        raise HTTPException(
            status_code=400,
            detail=str(error)
        )


from backend.services.hybrid_search import HybridSearchEngine


class HybridSearchRequest(BaseModel):

    query: str

    top_k: int = Field(
        default=5,
        ge=1,
        le=20
    )


@app.post("/hybrid-search")
def hybrid_search(request: HybridSearchRequest):

    try:

        engine = HybridSearchEngine(vector_store)

        results = engine.search(
            query=request.query,
            top_k=request.top_k
        )

        return {
            "query": request.query,
            "search_method": "BM25 + FAISS + RRF",
            "total_results": len(results),
            "results": results
        }

    except ValueError as error:

        raise HTTPException(
            status_code=400,
            detail=str(error)
        )
