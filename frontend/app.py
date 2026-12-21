
import streamlit as st
import requests


API_URL = "http://127.0.0.1:8002"

st.set_page_config(
    page_title="AI Document Intelligence",
    page_icon="🧠",
    layout="wide"
)

st.markdown("""
<style>
.block-container {
    padding-top: 2rem;
    max-width: 1200px;
}
.stButton > button {
    width: 100%;
    border-radius: 10px;
}
[data-testid="stMetric"] {
    border: 1px solid rgba(128,128,128,0.3);
    padding: 15px;
    border-radius: 12px;
}
</style>
""", unsafe_allow_html=True)


if "messages" not in st.session_state:
    st.session_state.messages = []

if "uploaded_files" not in st.session_state:
    st.session_state.uploaded_files = []


def get_statistics():
    try:
        response = requests.get(
            f"{API_URL}/statistics",
            timeout=5
        )
        response.raise_for_status()
        return response.json()

    except requests.RequestException:
        return None


def upload_document(file):
    response = requests.post(
        f"{API_URL}/upload",
        files={
            "file": (
                file.name,
                file.getvalue(),
                file.type
            )
        },
        timeout=180
    )

    response.raise_for_status()
    return response.json()


def ask_question(question, filenames=None):
    response = requests.post(
        f"{API_URL}/ask",
        json={
            "question": question,
            "top_k": 3,
            "filenames": filenames or []
        },
        timeout=180
    )

    response.raise_for_status()
    return response.json()


def display_sources(sources):
    if sources:
        with st.expander("📚 View document sources"):
            for index, source in enumerate(
                sources, start=1
            ):
                st.markdown(
                    f"**Source {index}: "
                    f"{source['filename']}**"
                )

                page = source.get("page")

                if page is not None:
                    st.caption(f"Page: {page}")

                st.caption(
                    f"Similarity score: "
                    f"{source['score']:.4f}"
                )

                st.write(source["text"])
                st.divider()


# Sidebar

with st.sidebar:

    st.title("📂 Document Workspace")

    st.caption(
        "Upload PDFs, Word documents, text files and scanned images. OCR is applied automatically when needed."
    )

    uploaded_files = st.file_uploader(
        "Choose documents",
        type=["pdf", "docx", "txt", "png", "jpg", "jpeg"],
        accept_multiple_files=True
    )

    if st.button(
        "🚀 Process Documents",
        type="primary"
    ):

        if not uploaded_files:
            st.warning("Please select a document.")

        else:
            for file in uploaded_files:

                try:
                    with st.spinner(
                        f"Processing {file.name}..."
                    ):
                        result = upload_document(file)

                    st.session_state.uploaded_files.append(
                        result["filename"]
                    )

                    st.success(
                        f"{file.name} indexed successfully!"
                    )

                    st.caption(
                        f"Words: {result['word_count']} | "
                        f"Chunks: {result['indexed_chunks']}"
                    )

                except requests.RequestException as error:
                    st.error(
                        f"Upload failed: {error}"
                    )

    st.divider()

    st.subheader("📊 Document Statistics")

    stats = get_statistics()

    if stats is not None:

        st.metric(
            "Indexed Documents",
            stats["total_documents"]
        )

        st.metric(
            "Text Chunks",
            stats["total_chunks"]
        )

        st.success("Backend connected")

    else:
        st.error("Backend is offline")

    st.divider()

    if st.session_state.uploaded_files:

        st.subheader("📄 Uploaded This Session")

        for filename in set(
            st.session_state.uploaded_files
        ):
            st.write(f"📄 {filename}")

    if st.button("🗑️ Clear Chat History"):
        st.session_state.messages = []
        st.rerun()

    st.divider()

    st.caption(
        "Powered by FastAPI, FAISS, "
        "Sentence Transformers and FLAN-T5"
    )


from comparison_dashboard import render_comparison_dashboard

workspace = st.sidebar.radio(
    "Select Workspace",
    ["Document Q&A", "Compare Documents", "Hybrid Search"]
)

if workspace == "Compare Documents":
    render_comparison_dashboard()
    st.stop()


if workspace == "Hybrid Search":
    from hybrid_search_dashboard import render_hybrid_search_dashboard
    render_hybrid_search_dashboard()
    st.stop()

# Main application

try:
    document_response = requests.get(f"{API_URL}/documents", timeout=5)
    document_response.raise_for_status()
    indexed_names = document_response.json()["documents"]
except (requests.RequestException, KeyError, ValueError):
    st.error("Cannot load the document list. Start the backend and refresh.")
    st.stop()

qa_filenames = st.multiselect(
    "Restrict answers to documents (optional)",
    options=indexed_names,
    key="qa_documents"
)
st.caption("Leave empty to search all indexed documents.")

def show_answer_status(status):
    labels = {
        "quoted_answer": "Answer matched text in the retrieved evidence.",
        "evidence_excerpt": "Evidence excerpt shown; verify the answer yourself.",
        "insufficient_evidence": "No sufficiently matching evidence was found."
    }
    if status in labels:
        st.caption(labels[status])

st.title("🧠 AI Document Intelligence Assistant")

st.markdown(
    "Upload documents, ask questions, and receive "
    "AI-generated answers with source references."
)

st.divider()

if not st.session_state.messages:

    st.info(
        "Upload a document using the sidebar "
        "and start asking questions."
    )

    col1, col2, col3 = st.columns(3)

    with col1:
        st.markdown("### 📄 Document Analysis")
        st.caption(
            "Extract information from PDF, DOCX and TXT."
        )

    with col2:
        st.markdown("### 🔍 Semantic Search")
        st.caption(
            "Find relevant content using AI embeddings."
        )

    with col3:
        st.markdown("### 🤖 AI Question Answering")
        st.caption(
            "Generate answers using retrieved documents."
        )


# Display previous messages

for message in st.session_state.messages:

    with st.chat_message(message["role"]):

        st.write(message["content"])
        show_answer_status(message.get("answer_status"))

        display_sources(
            message.get("sources", [])
        )


# Chat input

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

        try:
            with st.spinner(
                "Analyzing documents..."
            ):
                result = ask_question(question, qa_filenames)

            answer = result["answer"]
            sources = result.get("sources", [])

            st.write(answer)
            show_answer_status(result.get("answer_status"))

            display_sources(sources)

            st.session_state.messages.append({
                "role": "assistant",
                "content": answer,
                "sources": sources,
                "answer_status": result.get("answer_status")
            })

        except requests.RequestException as error:

            st.error(
                f"Unable to generate answer: {error}"
            )


