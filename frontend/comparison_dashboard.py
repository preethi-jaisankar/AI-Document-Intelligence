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


    st.divider()

    st.subheader("AI Contradiction Detection")

    st.caption(
        "Use Natural Language Inference to identify "
        "potentially conflicting statements."
    )

    if st.button("Detect Potential Contradictions"):

        st.session_state.pop("nli_result", None)

        try:

            with st.spinner(
                "AI is analyzing statement relationships..."
            ):

                response = requests.post(
                    f"{API_URL}/contradictions",
                    json={
                        "query": result["query"],
                        "filenames": [
                            document["filename"]
                            for document in result["comparison"]
                        ],
                        "top_k": top_k
                    },
                    timeout=300
                )

                response.raise_for_status()

                st.session_state.nli_result = {
                    "comparison": result,
                    "data": response.json()
                }

        except requests.RequestException as error:

            st.error(f"AI analysis failed: {error}")

    saved_nli = st.session_state.get("nli_result")

    if saved_nli and saved_nli["comparison"] == result:

        nli = saved_nli["data"]

        col1, col2 = st.columns(2)

        col1.metric(
            "Statement Pairs Analyzed",
            nli["pairs_analyzed"]
        )

        col2.metric(
            "Potential Contradictions",
            nli["potential_contradictions"]
        )

        st.caption(
            f"Unrelated pairs filtered: {nli.get('pairs_filtered', 0)} | "
            f"Different explicit years skipped: {nli.get('scope_skipped', 0)}"
        )

        if nli.get("pair_limit_reached"):
            st.info("The analysis reached its statement-pair limit.")

        if not nli["findings"]:

            st.info(
                "No potential contradictions were detected "
                "among the analyzed statement pairs."
            )

        for index, finding in enumerate(
            nli["findings"], start=1
        ):

            with st.expander(
                f"Potential Conflict {index}",
                expanded=True
            ):

                st.warning(
                    f"Model score: "
                    f"{finding['model_score']:.2%}"
                )

                col_a, col_b = st.columns(2)

                with col_a:

                    st.markdown(
                        f"**{finding['document_a']}**"
                    )

                    st.write(finding["statement_a"])

                    if finding["page_a"] is not None:
                        st.caption(f"Page: {finding['page_a']}")

                with col_b:

                    st.markdown(
                        f"**{finding['document_b']}**"
                    )

                    st.write(finding["statement_b"])

                    if finding["page_b"] is not None:
                        st.caption(f"Page: {finding['page_b']}")

        st.caption(
            "AI predictions require human verification. "
            "Different dates, policies and contexts may "
            "explain apparent contradictions."
        )

        st.download_button(
            "Download AI Contradiction Report",
            data=json.dumps(nli, indent=4, ensure_ascii=False),
            file_name="contradiction_report.json",
            mime="application/json"
        )
