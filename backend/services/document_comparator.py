class DocumentComparator:

    def __init__(self, vector_store):
        self.vector_store = vector_store

    def compare_documents(
        self,
        query,
        filenames,
        top_k=3
    ):

        query = query.strip()

        if not query:
            raise ValueError("Query cannot be empty.")

        filenames = list(dict.fromkeys(filenames))

        if len(filenames) < 2:
            raise ValueError(
                "Select at least two different documents."
            )

        available = self.vector_store.list_documents()

        comparison = []

        for filename in filenames:

            if filename not in available:
                raise ValueError(
                    f"Document not found: {filename}"
                )

            evidence = self.vector_store.search_by_document(
                query=query,
                filename=filename,
                top_k=top_k
            )

            comparison.append({
                "filename": filename,
                "evidence": evidence,
                "evidence_count": len(evidence)
            })

        return {
            "query": query,
            "documents_compared": len(comparison),
            "comparison": comparison
        }