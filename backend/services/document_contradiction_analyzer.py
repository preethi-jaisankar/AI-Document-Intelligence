"""Flag potential same-topic, same-period contradictions for human review."""
from itertools import combinations
from backend.services.contradiction_detector import ContradictionDetector
from backend.services.reliable_qa import sentences, topic_terms, years, tokens

GENERIC = set("employee student company organization policy document must may might can cannot could should allowed permitted prohibited required require mandatory optional not no never yes same different apply applicable".split())

class DocumentContradictionAnalyzer:
    def __init__(self):
        self.detector = ContradictionDetector()

    def extract_sentences(self, evidence):
        result = []
        seen = set()
        for source in evidence:
            for sentence in sentences(source["text"]):
                key = tuple(tokens(sentence))
                if len(sentence.split()) >= 4 and key not in seen:
                    result.append({"text": sentence, "page": source.get("page")})
                    seen.add(key)
        return result[:5]

    @staticmethod
    def same_topic(a, b):
        left = topic_terms(a) - GENERIC
        right = topic_terms(b) - GENERIC
        if not left or not right or tokens(a) == tokens(b):
            return False
        return len(left & right) / min(len(left), len(right)) >= 0.5

    def analyze(self, comparison_result):
        findings = []
        pairs_analyzed = pairs_filtered = scope_skipped = 0
        max_pairs = 50
        for da, db in combinations(comparison_result["comparison"], 2):
            for a in self.extract_sentences(da["evidence"]):
                for b in self.extract_sentences(db["evidence"]):
                    if pairs_analyzed >= max_pairs:
                        break
                    ya = years(da["filename"]) | years(a["text"])
                    yb = years(db["filename"]) | years(b["text"])
                    if ya and yb and ya.isdisjoint(yb):
                        scope_skipped += 1
                        continue
                    if not self.same_topic(a["text"], b["text"]):
                        pairs_filtered += 1
                        continue
                    result = self.detector.analyze(a["text"], b["text"])
                    pairs_analyzed += 1
                    if result["relationship"] == "contradiction" and result["model_score"] >= 0.80:
                        findings.append({"document_a": da["filename"], "document_b": db["filename"],
                                         "page_a": a["page"], "page_b": b["page"], **result})
        findings.sort(key=lambda item: item["model_score"], reverse=True)
        return {"pairs_analyzed": pairs_analyzed, "pairs_filtered": pairs_filtered,
                "scope_skipped": scope_skipped, "potential_contradictions": len(findings),
                "findings": findings, "pair_limit_reached": pairs_analyzed >= max_pairs}
