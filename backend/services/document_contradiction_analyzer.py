import re
from itertools import combinations

from backend.services.contradiction_detector import (
    ContradictionDetector
)


class DocumentContradictionAnalyzer:

    def __init__(self):
        self.detector = ContradictionDetector()

    def extract_sentences(self, evidence):

        sentences = []

        for source in evidence:

            text = source["text"].lstrip("\ufeff")

            parts = re.split(
                r"(?<=[.!?])\s+",
                text
            )

            for sentence in parts:

                sentence = sentence.strip()

                if len(sentence.split()) >= 4:

                    sentences.append({
                        "text": sentence,
                        "page": source.get("page")
                    })

        return sentences[:5]

    def analyze(self, comparison_result):

        documents = comparison_result["comparison"]

        findings = []
        pairs_analyzed = 0
        max_pairs = 50

        for document_a, document_b in combinations(
            documents, 2
        ):

            sentences_a = self.extract_sentences(
                document_a["evidence"]
            )

            sentences_b = self.extract_sentences(
                document_b["evidence"]
            )

            for sentence_a in sentences_a:

                for sentence_b in sentences_b:

                    if pairs_analyzed >= max_pairs:
                        break

                    result = self.detector.analyze(
                        sentence_a["text"],
                        sentence_b["text"]
                    )

                    pairs_analyzed += 1

                    if (
                        result["relationship"] == "contradiction"
                        and result["model_score"] >= 0.80
                    ):

                        findings.append({
                            "document_a": document_a["filename"],
                            "document_b": document_b["filename"],
                            "page_a": sentence_a["page"],
                            "page_b": sentence_b["page"],
                            **result
                        })

        findings.sort(
            key=lambda item: item["model_score"],
            reverse=True
        )

        return {
            "pairs_analyzed": pairs_analyzed,
            "potential_contradictions": len(findings),
            "findings": findings,
            "pair_limit_reached": pairs_analyzed >= max_pairs
        }
