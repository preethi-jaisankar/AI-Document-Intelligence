import json

import requests
import streamlit as st


API_URL = "http://127.0.0.1:8002"


def render_hybrid_search_dashboard():

    st.header("Hybrid Document Search")

    st.caption(
        "Search documents using semantic similarity, "
        "BM25 keyword matching and Reciprocal Rank Fusion."
    )

    col1, col2, col3 = st.columns(3)

    col1.metric("Semantic Engine", "FAISS")
    col2.metric("Keyword Engine", "BM25")
    col3.metric("Rank Fusion", "RRF")

    st.divider()

    query = st.text_input(
        "Enter your search query",
        placeholder="Example: minimum CGPA requirement"
    )

    top_k = st.slider(
        "Number of search results",
        min_value=1,
        max_value=10,
        value=5
    )

    if st.button("Run Hybrid Search", type="primary"):

        st.session_state.pop("hybrid_result", None)

        if not query.strip():

            st.warning("Please enter a search query.")

        else:

            try:

                with st.spinner("Searching indexed documents..."):

                    response = requests.post(
                        f"{API_URL}/hybrid-search",
                        json={
                            "query": query,
                            "top_k": top_k
                        },
                        timeout=180
                    )

                    response.raise_for_status()

                    st.session_state.hybrid_result = (
                        response.json()
                    )

            except requests.RequestException as error:

                st.error(f"Hybrid search failed: {error}")

    result = st.session_state.get("hybrid_result")

    if not result:
        return

    results = result["results"]

    st.divider()

    st.subheader("Search Results")

    st.caption(
        f"Query: {result['query']}"
    )

    col1, col2 = st.columns(2)

    col1.metric(
        "Results Retrieved",
        result["total_results"]
    )

    col2.metric(
        "Matched by Both Engines",
        sum(
            item["semantic_rank"] is not None
            and item["keyword_rank"] is not None
            for item in results
        )
    )

    if not results:

        st.info("No indexed document evidence was retrieved.")

        return

    rows = []

    for rank, item in enumerate(results, 1):

        rows.append({
            "Rank": rank,
            "Document": item["filename"],
            "Semantic Rank": item["semantic_rank"],
            "Keyword Rank": item["keyword_rank"],
            "BM25 Score": round(item["bm25_score"], 4),
            "Hybrid Score": round(item["hybrid_score"], 6)
        })

    st.dataframe(
        rows,
        use_container_width=True,
        hide_index=True
    )

    st.subheader("Retrieved Evidence")

    for rank, item in enumerate(results, 1):

        with st.expander(
            f"#{rank} - {item['filename']}",
            expanded=rank == 1
        ):

            col1, col2, col3 = st.columns(3)

            col1.metric(
                "Semantic Rank",
                item["semantic_rank"]
                if item["semantic_rank"] is not None
                else "N/A"
            )

            col2.metric(
                "Keyword Rank",
                item["keyword_rank"]
                if item["keyword_rank"] is not None
                else "N/A"
            )

            col3.metric(
                "Hybrid Score",
                f"{item['hybrid_score']:.6f}"
            )

            if item.get("page") is not None:

                st.caption(f"Page: {item['page']}")

            st.write(item["text"].lstrip("\ufeff"))

    st.caption(
        "Hybrid scores represent fused retrieval rankings, "
        "not probabilities or answer accuracy."
    )

    st.download_button(
        "Download Hybrid Search Report",
        data=json.dumps(
            result,
            indent=4,
            ensure_ascii=False
        ),
        file_name="hybrid_search_report.json",
        mime="application/json"
    )
