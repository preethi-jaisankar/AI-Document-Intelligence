import json
import requests
import streamlit as st


API_URL = "http://127.0.0.1:8002"

LABELS = {
    "minimum_cgpa": "Minimum CGPA",
    "active_backlogs": "Active Backlogs",
    "attendance_percent": "Attendance (%)",
    "maximum_companies": "Maximum Companies",
    "internship": "Internship Requirement"
}


def render_comparison_dashboard():

    st.header("Cross-Document Intelligence")

    st.caption(
        "Compare documents, identify differences "
        "and inspect supporting evidence."
    )

    try:

        response = requests.get(
            f"{API_URL}/documents",
            timeout=30
        )

        response.raise_for_status()

        documents = response.json()["documents"]

    except requests.RequestException as error:

        st.error(f"Unable to load documents: {error}")
        return

    if len(documents) < 2:

        st.warning(
            "Upload at least two different documents."
        )

        return

    selected = st.multiselect(
        "Select documents to compare",
        options=documents,
        key="comparison_documents"
    )

    query = st.text_area(
        "Comparison question",
        value="Compare placement eligibility requirements",
        key="comparison_query"
    )

    top_k = st.slider(
        "Evidence chunks per document",
        min_value=1,
        max_value=10,
        value=3
    )

    if st.button(
        "Analyze Documents",
        type="primary"
    ):

        st.session_state.pop("comparison_result", None)

        if len(selected) < 2:

            st.warning("Select at least two documents.")

        elif not query.strip():

            st.warning("Enter a comparison question.")

        else:

            try:

                with st.spinner(
                    "Analyzing selected documents..."
                ):

                    response = requests.post(
                        f"{API_URL}/compare",
                        json={
                            "query": query,
                            "filenames": selected,
                            "top_k": top_k
                        },
                        timeout=180
                    )

                    response.raise_for_status()

                    st.session_state.comparison_result = (
                        response.json()
                    )

            except requests.RequestException as error:

                st.error(f"Comparison failed: {error}")

    result = st.session_state.get("comparison_result")

    if not result:
        return

    st.divider()

    st.subheader("Comparison Overview")

    st.caption(
        f"Last analyzed question: {result['query']}"
    )

    analysis = result.get("analysis", {})

    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "Documents",
        result["documents_compared"]
    )

    col2.metric(
        "Differences",
        analysis.get("total_differences", 0)
    )

    col3.metric(
        "Similarities",
        analysis.get("total_similarities", 0)
    )

    col4.metric(
        "Missing Evidence",
        analysis.get("insufficient_evidence", 0)
    )

    st.subheader("Document Comparison Matrix")

    rows = []

    for finding in analysis.get("findings", []):

        status = finding["status"]

        row = {
            "Parameter": LABELS.get(
                finding["attribute"],
                finding["attribute"]
            )
        }

        for filename, value in finding["values"].items():

            row[filename] = (
                value if value is not None
                else "Not found"
            )

        row["Status"] = status.replace("_", " ").title()

        rows.append(row)

    if rows:

        st.dataframe(
            rows,
            use_container_width=True,
            hide_index=True
        )

    st.subheader("Difference Analysis")

    for finding in analysis.get("findings", []):

        label = LABELS.get(
            finding["attribute"],
            finding["attribute"]
        )

        values = " | ".join(
            f"{filename}: {value if value is not None else 'Not found'}"
            for filename, value
            in finding["values"].items()
        )

        if finding["status"] == "difference":

            st.warning(f"{label}: {values}")

        elif finding["status"] == "similarity":

            st.success(f"{label}: {values}")

        else:

            st.info(f"{label}: Insufficient evidence")

    st.caption(
        "Differences are not necessarily contradictions. "
        "The current analyzer supports placement-policy attributes."
    )

    st.subheader("Supporting Document Evidence")

    for document in result["comparison"]:

        with st.expander(
            document["filename"],
            expanded=True
        ):

            st.caption(
                f"Retrieved chunks: {document['evidence_count']}"
            )

            for source in document["evidence"]:

                page = source.get("page")

                if page is not None:
                    st.caption(f"Page: {page}")

                score = source.get("score", 0)

                st.caption(
                    f"Semantic similarity: {score:.4f}"
                )

                st.progress(
                    max(0.0, min(1.0, float(score)))
                )

                st.write(
                    source["text"].lstrip("\ufeff")
                )

                st.divider()

    st.caption(
        "Similarity scores measure retrieval relevance, "
        "not answer accuracy or confidence."
    )

    st.subheader("Export Analysis")

    st.download_button(
        label="Download Comparison Report",
        data=json.dumps(
            result,
            indent=4,
            ensure_ascii=False
        ),
        file_name="document_comparison_report.json",
        mime="application/json"
    )
