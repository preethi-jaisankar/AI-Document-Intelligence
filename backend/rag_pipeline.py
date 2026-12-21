
from backend.services.text_chunker import chunk_text
from backend.services.vector_store import VectorStore
from backend.services.llm_service import generate_answer


vector_store = VectorStore()


def index_document(document):
    chunks = []

    for page in document["pages"]:
        page_chunks = chunk_text(page["text"])

        for chunk in page_chunks:
            chunks.append({
                "filename": document["filename"],
                "page": page["page"],
                "text": chunk
            })

    vector_store.add_documents(chunks)

    return len(chunks)


def retrieve_context(question, top_k=3):
    return HybridSearchEngine(vector_store).search(question, top_k)


def answer_question(question, top_k=3, filenames=None):
    from backend.services.reliable_qa import ReliableQA
    return ReliableQA(vector_store, generate_answer).answer(question, top_k, filenames)


def get_document_statistics():
    return {
        "total_chunks": len(vector_store.chunks),
        "total_documents": len({
            chunk["filename"]
            for chunk in vector_store.chunks
        })
    }

from backend.services.hybrid_search import HybridSearchEngine

