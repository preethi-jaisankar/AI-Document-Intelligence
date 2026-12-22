import math
import re

from collections import Counter


class HybridSearchEngine:

    def __init__(self, vector_store):
        self.vector_store = vector_store

    @staticmethod
    def tokenize(text):

        return re.findall(
            r"\w+(?:\.\d+)?",
            text.lower()
        )

    @staticmethod
    def document_key(document):

        return (
            document.get("filename"),
            document.get("page"),
            document.get("text")
        )

    def keyword_search(self, query, documents, top_k=10):

        if not documents:
            return []

        query_tokens = set(self.tokenize(query))

        corpus = [
            self.tokenize(document["text"])
            for document in documents
        ]

        total_documents = len(corpus)

        average_length = (
            sum(len(tokens) for tokens in corpus)
            / total_documents
        )

        if average_length == 0:
            return []

        k1 = 1.5
        b = 0.75

        document_frequency = Counter()

        for tokens in corpus:
            document_frequency.update(set(tokens))

        results = []

        for document, tokens in zip(documents, corpus):

            frequencies = Counter(tokens)

            score = 0.0

            for term in query_tokens:

                frequency = frequencies.get(term, 0)

                if frequency == 0:
                    continue

                df = document_frequency[term]

                idf = math.log(
                    1 + (
                        total_documents - df + 0.5
                    ) / (df + 0.5)
                )

                denominator = frequency + k1 * (
                    1 - b + b * len(tokens) / average_length
                )

                score += idf * (
                    frequency * (k1 + 1)
                ) / denominator

            if score > 0:

                results.append({
                    **document,
                    "bm25_score": score
                })

        results.sort(
            key=lambda item: item["bm25_score"],
            reverse=True
        )

        return results[:top_k]

    def reciprocal_rank_fusion(
        self,
        semantic_results,
        keyword_results,
        top_k=5,
        rank_constant=60
    ):

        combined = {}

        for method, results in [
            ("semantic", semantic_results),
            ("keyword", keyword_results)
        ]:

            seen = set()

            for rank, document in enumerate(results, 1):

                key = self.document_key(document)

                if key in seen:
                    continue

                seen.add(key)

                if key not in combined:

                    combined[key] = {
                        **document,
                        "hybrid_score": 0.0,
                        "semantic_rank": None,
                        "keyword_rank": None,
                        "bm25_score": 0.0
                    }

                entry = combined[key]

                entry["hybrid_score"] += (
                    1 / (rank_constant + rank)
                )

                entry[f"{method}_rank"] = rank

                if method == "keyword":

                    entry["bm25_score"] = document[
                        "bm25_score"
                    ]

        ranked = sorted(
            combined.values(),
            key=lambda item: item["hybrid_score"],
            reverse=True
        )

        return ranked[:top_k]

    def search(self, query, top_k=5):

        if not query.strip():
            raise ValueError("Search query cannot be empty.")

        if top_k < 1:
            raise ValueError("top_k must be positive.")

        if self.vector_store.index is None:
            return []

        total_chunks = self.vector_store.index.ntotal

        if total_chunks == 0:
            return []

        documents = self.vector_store.search(
            query,
            top_k=total_chunks
        )

        candidate_limit = max(top_k * 3, 10)

        semantic_results = documents[:candidate_limit]

        keyword_results = self.keyword_search(
            query,
            documents,
            top_k=candidate_limit
        )

        return self.reciprocal_rank_fusion(
            semantic_results,
            keyword_results,
            top_k=top_k
        )
