
# AI Document Intelligence & Research Assistant
# Version 8.0 - Streamlit Frontend

import os
import streamlit as st
import requests


# ================= CONFIGURATION =================

API_URL = os.getenv("API_URL", "http://127.0.0.1:8000")

st.set_page_config(
    page_title="AI Document Intelligence",
    layout="wide",
    initial_sidebar_state="expanded"
)


# ================= CUSTOM STYLING =================

st.markdown("""
<style>

.block-container {
    padding-top: 2rem;
    padding-bottom: 2rem;
    max-width: 1250px;
}

[data-testid="stMetric"] {
    border: 1px solid #64748b55;
    border-radius: 12px;
    padding: 18px;
}

.stButton > button {
    border-radius: 8px;
    font-weight: 600;
}

</style>
""", unsafe_allow_html=True)


# ================= API COMMUNICATION =================

def api_request(method, endpoint, **kwargs):

    try:

        response = requests.request(
            method,
            API_URL + endpoint,
            timeout=600,
            **kwargs
        )

        if response.status_code >= 400:

            try:
                detail = response.json().get(
                    "detail", response.text
                )
            except ValueError:
                detail = response.text

            st.error(f"API error: {detail}")
            return None

        return response.json()

    except requests.exceptions.ConnectionError:

        st.error(
            "Backend is not running. "
            "Start the FastAPI server in VS Code."
        )

    except requests.exceptions.Timeout:

        st.error(
            "The request timed out. Please try again."
        )

    except requests.exceptions.RequestException as error:

        st.error(f"Connection error: {error}")

    return None


# ================= SESSION STATE =================

if "messages" not in st.session_state:
    st.session_state.messages = []

if "summary" not in st.session_state:
    st.session_state.summary = None


# ================= BACKEND STATUS =================

health = api_request("GET", "/health")

document_data = (
    api_request("GET", "/documents")
    if health else None
)

documents = (
    document_data.get("documents", [])
    if document_data else []
)


# ================= SIDEBAR =================

with st.sidebar:

    st.title("DocIntel AI")

    st.caption(
        "AI Document Intelligence & Research Assistant"
    )

    st.divider()

    if health:
        st.success("Backend connected")
    else:
        st.error("Backend disconnected")

    st.subheader("Navigation")

    page = st.radio(
        "Go to",
        [
            "Dashboard",
            "Upload PDF",
            "Document Library",
            "AI Chat",
            "AI Summarization",
            "Semantic Search",
            "About Project"
        ],
        label_visibility="collapsed"
    )

    st.divider()

    st.subheader("AI Configuration")

    st.caption("Language model")
    st.code("Qwen 2.5 - 1.5B")

    st.caption("Embedding model")
    st.code("all-MiniLM-L6-v2")

    st.caption("Vector database")
    st.code("FAISS")

    st.divider()

    st.caption("Developed by Preethi")
    st.caption("Version 8.0")


# ================= SOURCE DISPLAY =================

def show_sources(sources):

    if not sources:
        return

    with st.expander(
        f"Retrieved sources ({len(sources)})"
    ):

        for source in sources:

            st.markdown(
                f"**[{source.get('citation', '')}] "
                f"{source['document']} - "
                f"Page {source['page']}**"
            )

            score = source.get("similarity")

            if score is not None:

                st.caption(
                    f"Cosine similarity: {score:.4f}"
                )

            if "cited" in source:

                if source["cited"]:
                    st.caption("Cited in AI answer")
                else:
                    st.caption(
                        "Retrieved supporting passage"
                    )

            st.write(source.get("text", ""))

            st.divider()


# ================= DASHBOARD =================

if page == "Dashboard":

    st.title("AI Document Intelligence")

    st.markdown(
        "Upload, analyze, search and interact "
        "with your documents using artificial intelligence."
    )

    st.divider()

    col1, col2, col3, col4 = st.columns(4)

    total_pages = sum(
        doc["pages"] for doc in documents
    )

    total_words = sum(
        doc["words"] for doc in documents
    )

    total_vectors = (
        health.get("vectors", 0)
        if health else 0
    )

    col1.metric("Documents", len(documents))
    col2.metric("Total Pages", total_pages)
    col3.metric("Extracted Words", total_words)
    col4.metric("AI Vectors", total_vectors)

    st.divider()

    st.subheader("Application Features")

    left, right = st.columns(2)

    with left:

        with st.container(border=True):

            st.subheader("PDF Processing")

            st.write(
                "Extract readable text from PDF files "
                "and divide it into searchable chunks."
            )

        with st.container(border=True):

            st.subheader("AI Question Answering")

            st.write(
                "Ask questions about your documents "
                "using retrieval-augmented generation."
            )

    with right:

        with st.container(border=True):

            st.subheader("Semantic Search")

            st.write(
                "Find relevant information based "
                "on meaning rather than exact keywords."
            )

        with st.container(border=True):

            st.subheader("AI Summarization")

            st.write(
                "Generate concise summaries of "
                "document content using a local AI model."
            )

    st.subheader("Available Documents")

    if documents:

        st.dataframe(
            [
                {
                    "Document": doc["name"],
                    "Pages": doc["pages"],
                    "Words": doc["words"],
                    "Chunks": doc["chunks"]
                }
                for doc in documents
            ],
            width="stretch",
            hide_index=True
        )

    else:

        st.info(
            "No documents available. "
            "Select Upload PDF to get started."
        )


# ================= UPLOAD PDF =================

elif page == "Upload PDF":

    st.title("Upload PDF")

    st.write(
        "Upload a PDF to extract text and "
        "generate searchable AI embeddings."
    )

    uploaded_file = st.file_uploader(
        "Choose a PDF document",
        type=["pdf"]
    )

    if uploaded_file is not None:

        st.write("Filename:", uploaded_file.name)

        st.write(
            "File size:",
            f"{uploaded_file.size / 1024:.2f} KB"
        )

        if st.button(
            "Process Document",
            type="primary",
            disabled=not health
        ):

            with st.spinner(
                "Extracting text and generating embeddings..."
            ):

                files = {
                    "file": (
                        uploaded_file.name,
                        uploaded_file.getvalue(),
                        "application/pdf"
                    )
                }

                result = api_request(
                    "POST",
                    "/upload",
                    files=files
                )

            if result:

                st.success(result["message"])

                if "pages" in result:

                    col1, col2, col3 = st.columns(3)

                    col1.metric(
                        "Pages", result["pages"]
                    )

                    col2.metric(
                        "Words", result["words"]
                    )

                    col3.metric(
                        "Chunks", result["chunks"]
                    )


# ================= DOCUMENT LIBRARY =================

elif page == "Document Library":

    st.title("Document Library")

    if not documents:

        st.info("No documents available.")

    else:

        st.caption(
            f"{len(documents)} document(s) available"
        )

        for doc in documents:

            with st.container(border=True):

                st.subheader(doc["name"])

                col1, col2, col3 = st.columns(3)

                col1.metric("Pages", doc["pages"])
                col2.metric("Words", doc["words"])
                col3.metric("Chunks", doc["chunks"])

                if st.button(
                    "Preview Document",
                    key=doc["document_id"]
                ):

                    result = api_request(
                        "GET",
                        "/documents/" + doc["document_id"]
                    )

                    if result:

                        st.text_area(
                            "Extracted text",
                            result["text"],
                            height=300,
                            key="text_" + doc["document_id"]
                        )


# ================= AI CHAT =================

elif page == "AI Chat":

    st.title("AI Document Assistant")

    st.caption(
        "Ask questions about your uploaded documents."
    )

    if not documents:

        st.warning("Upload a PDF before asking questions.")

    else:

        if st.button("Clear Chat"):

            st.session_state.messages = []
            st.rerun()

        for message in st.session_state.messages:

            with st.chat_message(message["role"]):

                st.write(message["content"])

                show_sources(
                    message.get("sources", [])
                )

                if message.get("invalid_citations"):

                    st.warning(
                        "The AI returned invalid citation IDs."
                    )

        question = st.chat_input(
            "Ask a question about your documents..."
        )

        if question:

            st.session_state.messages.append({
                "role": "user",
                "content": question
            })

            with st.chat_message("user"):

                st.write(question)

            with st.chat_message("assistant"):

                with st.spinner(
                    "Searching documents and generating answer..."
                ):

                    result = api_request(
                        "POST",
                        "/ask",
                        json={"question": question}
                    )

                if result:

                    answer = result["answer"]

                    sources = result.get(
                        "sources", []
                    )

                    invalid_citations = result.get(
                        "invalid_citations", []
                    )

                    st.write(answer)

                    show_sources(sources)

                    if invalid_citations:

                        st.warning(
                            "The AI returned invalid citation IDs."
                        )

                    st.session_state.messages.append({
                        "role": "assistant",
                        "content": answer,
                        "sources": sources,
                        "invalid_citations": invalid_citations
                    })


# ================= AI SUMMARIZATION =================

elif page == "AI Summarization":

    st.title("AI Document Summarization")

    if not documents:

        st.info("Upload a document first.")

    else:

        document_map = {
            doc["document_id"]: doc
            for doc in documents
        }

        selected_id = st.selectbox(
            "Select a document",
            options=list(document_map.keys()),
            format_func=lambda item: (
                document_map[item]["name"]
            )
        )

        if st.button(
            "Generate AI Summary",
            type="primary"
        ):

            st.session_state.summary = None

            with st.spinner(
                "Analyzing document and generating summary..."
            ):

                result = api_request(
                    "POST",
                    "/summarize",
                    json={"document_id": selected_id}
                )

            if result:

                st.session_state.summary = result

        result = st.session_state.summary

        if (
            result
            and result["document_id"] == selected_id
        ):

            st.success("Summary generated successfully!")

            st.subheader(result["document"])

            st.write(result["summary"])

            pages = result.get(
                "extracted_pages", []
            )

            st.caption(
                "Pages with extracted text: "
                + ", ".join(map(str, pages))
            )

            st.download_button(
                "Download Summary",
                data=result["summary"],
                file_name="document_summary.txt",
                mime="text/plain"
            )


# ================= SEMANTIC SEARCH =================

elif page == "Semantic Search":

    st.title("AI Semantic Search")

    st.write(
        "Search your documents using "
        "meaning-based similarity."
    )

    with st.form("search_form"):

        query = st.text_input(
            "Enter your search query"
        )

        submitted = st.form_submit_button(
            "Search Documents",
            type="primary"
        )

    if submitted:

        if not query.strip():

            st.warning("Enter a search query.")

        else:

            with st.spinner(
                "Searching FAISS vector database..."
            ):

                result = api_request(
                    "POST",
                    "/search",
                    json={"question": query}
                )

            if result:

                results = result["results"]

                st.success(
                    f"Found {len(results)} passages."
                )

                for rank, item in enumerate(
                    results, start=1
                ):

                    with st.container(border=True):

                        st.subheader(
                            f"Result {rank}"
                        )

                        st.write(
                            "Document:",
                            item["document"]
                        )

                        st.write(
                            "Source page:",
                            item["page"]
                        )

                        st.metric(
                            "Cosine similarity",
                            f"{item['score']:.4f}"
                        )

                        st.progress(
                            max(
                                0.0,
                                min(1.0, item["score"])
                            )
                        )

                        st.write(item["text"])


# ================= ABOUT PROJECT =================

elif page == "About Project":

    st.title("About This Project")

    st.subheader(
        "AI Document Intelligence & Research Assistant"
    )

    st.write("""
    This application uses artificial intelligence,
    natural language processing, vector search and
    retrieval-augmented generation to help users
    analyze and interact with PDF documents.
    """)

    st.subheader("Technology Stack")

    technologies = {
        "Programming Language": "Python",
        "PDF Processing": "PyMuPDF",
        "Embeddings": "Sentence Transformers",
        "Vector Database": "FAISS",
        "Language Model": "Qwen 2.5",
        "Local AI Runtime": "Ollama",
        "Backend": "FastAPI",
        "Frontend": "Streamlit",
        "Storage": "JSON and NumPy",
        "API Communication": "REST API"
    }

    st.table(
        [
            {
                "Component": component,
                "Technology": technology
            }
            for component, technology
            in technologies.items()
        ]
    )

    st.subheader("System Architecture")

    st.code("""
PDF Document
      |
      v
Text Extraction (PyMuPDF)
      |
      v
Text Cleaning and Chunking
      |
      v
Sentence Transformer Embeddings
      |
      v
FAISS Vector Database
      |
      v
RAG + Ollama + Qwen
      |
      v
FastAPI REST Backend
      |
      v
Streamlit Web Interface
    """)

    st.subheader("Developer")

    st.write("Preethi")
    st.write("M.Tech Software Engineering")

    st.caption(
        "AI Document Intelligence - Version 8.0"
    )

