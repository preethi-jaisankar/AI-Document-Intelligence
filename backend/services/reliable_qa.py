"""Conservative, document-scoped retrieval and extractive answer checks."""
import re
from collections import defaultdict
from backend.services.hybrid_search import HybridSearchEngine

STOP = set("a an the is are was were be been being of in on at by for to from with and or as it its this that these those what which who when where why how does do did can could should would will has have had tell me about please".split())
ALIASES = {"required": "require", "requirement": "require", "requirements": "require", "requires": "require", "remotely": "remote", "working": "work", "employees": "employee", "students": "student", "documents": "document", "policies": "policy", "applications": "application"}

def tokens(text):
    return re.findall(r"\w+(?:\.\d+)?", text.casefold())

def years(text):
    return set(re.findall(r"(?<!\d)(?:19|20)\d{2}(?!\d)", text))

def topic_terms(text):
    return {ALIASES.get(t, t) for t in tokens(text) if t not in STOP and not re.fullmatch(r"(?:19|20)\d{2}", t)}

def sentences(text):
    return [s.strip() for s in re.split(r"(?<=[.!?])\s+|\n+", text.lstrip("\ufeff")) if s.strip()]

def exact_excerpt(answer, evidence):
    a, e = tokens(answer), tokens(evidence)
    if not a or answer.strip().casefold() in {"yes", "no", "unknown", "i don't know", "not enough information"}:
        return False
    return any(e[i:i+len(a)] == a for i in range(len(e)-len(a)+1))

class ReliableQA:
    # Heuristic thresholds, not calibrated probabilities.
    MIN_SIMILARITY = 0.30
    MIN_COVERAGE = 0.60

    def __init__(self, store, generator):
        self.store = store
        self.generator = generator

    def answer(self, question, top_k=3, filenames=None):
        question = question.strip()
        if not question or not 1 <= top_k <= 10:
            raise ValueError("Enter a question and choose top_k between 1 and 10.")
        selected = list(dict.fromkeys(filenames or []))
        with self.store.lock:
            available = self.store.list_documents()
            unknown = sorted(set(selected) - set(available))
            if unknown:
                raise ValueError("Unknown documents: " + ", ".join(unknown))
            index = self.store.index
            retrieved = self.store.search(question, top_k=index.ntotal) if index is not None and index.ntotal else []

        groups = defaultdict(list)
        for source in retrieved:
            if not selected or source["filename"] in selected:
                groups[source["filename"]].append(source)
        query_text = re.sub(r"[\w.-]+\.(?:pdf|docx|txt|png|jpe?g)\b", "", question, flags=re.I)
        terms = topic_terms(query_text)
        requested_years = years(question)
        engine = HybridSearchEngine(self.store)
        candidates = []
        for filename, docs in groups.items():
            # If the filename explicitly identifies a different year, do not mix versions.
            file_years = years(filename)
            if requested_years and file_years and not requested_years <= file_years:
                continue
            keywords = engine.keyword_search(query_text, docs, top_k=len(docs))
            ranked = engine.reciprocal_rank_fusion(docs, keywords, top_k=len(docs))
            best = None
            for chunk in ranked:
                score = float(chunk.get("score", 0))
                if score < self.MIN_SIMILARITY or not terms:
                    continue
                if requested_years and not requested_years <= (years(chunk["text"]) | file_years):
                    continue
                for sentence in sentences(chunk["text"]):
                    explicit_years = years(sentence)
                    if requested_years and explicit_years and not requested_years <= explicit_years:
                        continue
                    coverage = len(terms & topic_terms(sentence)) / len(terms)
                    if coverage < self.MIN_COVERAGE:
                        continue
                    rank = (coverage, chunk["hybrid_score"], score)
                    evidence = {**chunk, "text": sentence}
                    if best is None or rank > best[0]:
                        best = (rank, evidence)
            if best:
                candidates.append(best)
        candidates.sort(key=lambda item: item[0], reverse=True)
        # Explicitly chosen documents are all considered; global requests cap results.
        if not selected:
            candidates = candidates[:top_k]
        sources = []
        answers = []
        for _, evidence in candidates:
            generated = str(self.generator(question, evidence["text"])).strip()
            if exact_excerpt(generated, evidence["text"]):
                answer, status = generated, "quoted_answer"
            else:
                answer, status = evidence["text"], "evidence_excerpt"
            sources.append(evidence)
            answers.append({"filename": evidence["filename"], "answer": answer, "status": status})
        supported = {item["filename"] for item in answers}
        missing = [name for name in selected if name not in supported]
        for name in missing:
            answers.append({"filename": name, "answer": "Insufficient matching evidence.", "status": "insufficient_evidence"})
        if not sources:
            answer = "Insufficient matching evidence in the selected documents." if selected else "Insufficient matching evidence in the indexed documents. Upload a relevant document or rephrase your question."
            status = "insufficient_evidence"
        else:
            status = "evidence_excerpt" if any(a["status"] == "evidence_excerpt" for a in answers) else "quoted_answer"
            if len(answers) == 1:
                answer = answers[0]["answer"]
            else:
                answer = "\n\n".join(f'{a["filename"]}: {a["answer"]}' for a in answers)
        return {"question": question, "answer": answer, "answer_status": status,
                "sources": sources, "document_answers": answers, "requested_documents": selected,
                "documents_without_evidence": missing}
