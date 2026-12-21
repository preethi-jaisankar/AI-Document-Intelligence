"""Phase 8: reproducible synthetic-corpus evaluation of retrieval and QA.

Run from the project root using the project's Python virtual environment.
The benchmark indexes only artificial examples in a temporary directory.
"""
import argparse
import json
import os
import platform
import re
import sys
from pathlib import Path
from statistics import mean
from tempfile import TemporaryDirectory
from time import perf_counter

ROOT = Path(__file__).resolve().parent.parent
CORPUS = [
    {"filename": "placement_2025.txt", "page": 1, "text": "Placement policy 2025. Minimum CGPA requirement is 7.0. Students may apply for 5 companies."},
    {"filename": "placement_2026.txt", "page": 1, "text": "Placement policy 2026. Minimum CGPA requirement is 8.0. Students may apply for 3 companies. Minimum attendance requirement is 85 percent."},
    {"filename": "library.txt", "page": 1, "text": "The library loan period is 14 days. Students may borrow 4 books."},
    {"filename": "remote_work.txt", "page": 1, "text": "Employees may work remotely on Fridays. Remote work requires manager approval."},
    {"filename": "travel.txt", "page": 1, "text": "Travel expense claims must be submitted within 30 days."},
    {"filename": "lab.txt", "page": 1, "text": "Laboratory safety training is mandatory. Protective goggles are required."},
    {"filename": "scholarship.txt", "page": 1, "text": "The scholarship application deadline is March 15. Scholarship applications require a transcript."},
    {"filename": "support.txt", "page": 1, "text": "The technical support desk opens at 9 AM. Support requests require a ticket number."},
]

# Human-authored synthetic gold labels. These are not institutional policies.
CASES = [
    {"id": "q01", "question": "What is the minimum CGPA requirement in 2025?", "gold": ["placement_2025.txt"], "accepted": ["7.0"], "scope": ["placement_2025.txt"]},
    {"id": "q02", "question": "What is the minimum CGPA requirement in 2026?", "gold": ["placement_2026.txt"], "accepted": ["8.0"], "scope": ["placement_2026.txt"]},
    {"id": "q03", "question": "What is the minimum attendance requirement in 2026?", "gold": ["placement_2026.txt"], "accepted": ["85 percent", "85"], "scope": []},
    {"id": "q04", "question": "What is the library loan period?", "gold": ["library.txt"], "accepted": ["14 days", "14"], "scope": []},
    {"id": "q05", "question": "When may employees work remotely?", "gold": ["remote_work.txt"], "accepted": ["Fridays", "Friday"], "scope": []},
    {"id": "q06", "question": "When must travel expense claims be submitted?", "gold": ["travel.txt"], "accepted": ["30 days", "within 30 days", "30"], "scope": []},
    {"id": "q07", "question": "What protective equipment is required in the laboratory?", "gold": ["lab.txt"], "accepted": ["protective goggles", "goggles"], "scope": []},
    {"id": "q08", "question": "When is the scholarship application deadline?", "gold": ["scholarship.txt"], "accepted": ["March 15", "15 March"], "scope": []},
    {"id": "q09", "question": "When does the technical support desk open?", "gold": ["support.txt"], "accepted": ["9 AM", "9"], "scope": []},
    {"id": "q10", "question": "How many books may students borrow?", "gold": ["library.txt"], "accepted": ["4 books", "4"], "scope": []},
    {"id": "q11", "question": "What is the monthly internship salary?", "gold": [], "accepted": [], "scope": []},
    {"id": "q12", "question": "What is the company tax identification number?", "gold": [], "accepted": [], "scope": []},
    {"id": "q13", "question": "What is the library loan period?", "gold": [], "accepted": [], "scope": ["placement_2026.txt"]},
    {"id": "q14", "question": "What is the minimum CGPA requirement in 2027?", "gold": [], "accepted": [], "scope": ["placement_2026.txt"]},
]

def words(value):
    return re.findall(r"\w+(?:\.\d+)?", str(value).casefold())

def exact_match(answer, accepted):
    return any(words(answer) == words(expected) for expected in accepted)

def contains_expected(answer, accepted):
    actual = words(answer)
    for expected in accepted:
        target = words(expected)
        if target and any(actual[i:i+len(target)] == target for i in range(len(actual)-len(target)+1)):
            return True
    return False

def retrieval_metrics(results, relevant, k):
    relevant = set(relevant)
    if not relevant:
        raise ValueError("Retrieval scores require relevant documents.")
    # Rank unique document names, preserving first appearance.
    names = list(dict.fromkeys(results))[:k]
    hits = set(names) & relevant
    return {
        "recall_at_k": len(hits) / len(relevant),
        "hit_at_k": float(bool(hits)),
        "reciprocal_rank_at_k": next((1 / i for i, name in enumerate(names, 1) if name in relevant), 0.0),
    }

def average(values):
    return round(mean(values), 4) if values else None

def timed(fn):
    start = perf_counter()
    result = fn()
    return result, round((perf_counter() - start) * 1000, 2)

def self_test():
    assert retrieval_metrics(["x", "a", "a"], ["a", "b"], 3) == {
        "recall_at_k": 0.5, "hit_at_k": 1.0, "reciprocal_rank_at_k": 0.5}
    assert retrieval_metrics(["x"], ["a"], 3)["recall_at_k"] == 0
    assert exact_match("8.0.", ["8.0"])
    assert not exact_match("18.0", ["8.0"])
    assert contains_expected("Minimum CGPA requirement is 8.0.", ["8.0"])
    assert not contains_expected("Minimum CGPA requirement is 18.0.", ["8.0"])
    assert len(CASES) == len({c["id"] for c in CASES})
    assert all(set(c["gold"] + c["scope"]) <= {s["filename"] for s in CORPUS} for c in CASES)
    print("Benchmark metric self-checks: PASSED")

def evaluate(k):
    if not (ROOT / "backend/services/reliable_qa.py").is_file():
        raise RuntimeError("Place this script inside the evaluation folder of your Phase 7 project.")
    sys.path.insert(0, str(ROOT))
    from backend.services.vector_store import VectorStore
    from backend.services.hybrid_search import HybridSearchEngine
    from backend.services.reliable_qa import ReliableQA
    from backend.services.llm_service import generate_answer, MODEL_NAME

    previous = Path.cwd()
    rows = []
    with TemporaryDirectory(prefix="doc_intelligence_eval_") as temp:
        try:
            # Existing VectorStore uses relative paths. Isolate them.
            os.chdir(temp)
            store = VectorStore()
            _, index_ms = timed(lambda: store.add_documents(CORPUS))
            engine = HybridSearchEngine(store)
            qa = ReliableQA(store, generate_answer)
            print(f"Indexed {len(CORPUS)} synthetic documents in an isolated temporary directory.", flush=True)
            for case in CASES:
                q, gold, scope = case["question"], case["gold"], case["scope"]
                row = dict(case)
                if gold:
                    semantic, semantic_ms = timed(lambda: store.search(q, top_k=k))
                    hybrid, hybrid_ms = timed(lambda: engine.search(q, top_k=k))
                    row["retrieval"] = {}
                    for mode, retrieved, elapsed in (("semantic", semantic, semantic_ms), ("hybrid", hybrid, hybrid_ms)):
                        names = [r["filename"] for r in retrieved]
                        row["retrieval"][mode] = {"documents": names, **retrieval_metrics(names, gold, k), "latency_ms": elapsed}
                response, elapsed = timed(lambda: qa.answer(q, top_k=k, filenames=scope))
                status = response["answer_status"]
                sources = [s["filename"] for s in response["sources"]]
                abstained = status == "insufficient_evidence"
                # Score the expected source's answer separately from other docs.
                eligible = [a["answer"] for a in response["document_answers"]
                            if a["filename"] in gold and a["status"] != "insufficient_evidence"]
                row.update({
                    "answer": response["answer"], "answer_status": status, "sources": sources,
                    "abstained": abstained, "qa_latency_ms": elapsed,
                    "exact_match_with_gold_source": bool(gold) and any(exact_match(a, case["accepted"]) for a in eligible),
                    "expected_value_in_gold_source_answer": bool(gold) and any(contains_expected(a, case["accepted"]) for a in eligible),
                    "scope_respected": not scope or set(sources) <= set(scope),
                })
                rows.append(row)
                print(f"{case['id']}: {status} | {elapsed:.0f} ms", flush=True)
        finally:
            os.chdir(previous)
    answerable = [r for r in rows if r["gold"]]
    unsupported = [r for r in rows if not r["gold"]]
    scoped = [r for r in rows if r["scope"]]
    summary = {
        "retrieval_k": k,
        "total_questions": len(rows),
        "answerable_questions": len(answerable),
        "unsupported_questions": len(unsupported),
        "index_build_ms": index_ms,
        "retrieval": {},
        "qa": {
            "strict_exact_match": average([r["exact_match_with_gold_source"] for r in answerable]),
            "expected_value_present": average([r["expected_value_in_gold_source_answer"] for r in answerable]),
            "unsupported_abstention_rate": average([r["abstained"] for r in unsupported]),
            "answerable_false_abstention_rate": average([r["abstained"] for r in answerable]),
            "scope_compliance": average([r["scope_respected"] for r in scoped]),
            "mean_latency_ms_including_first_query": average([r["qa_latency_ms"] for r in rows]),
        },
    }
    for mode in ("semantic", "hybrid"):
        summary["retrieval"][mode] = {
            "recall_at_k": average([r["retrieval"][mode]["recall_at_k"] for r in answerable]),
            "hit_at_k": average([r["retrieval"][mode]["hit_at_k"] for r in answerable]),
            "mrr_at_k": average([r["retrieval"][mode]["reciprocal_rank_at_k"] for r in answerable]),
            "mean_latency_ms": average([r["retrieval"][mode]["latency_ms"] for r in answerable]),
        }
    return {
        "dataset": "Synthetic policy corpus v1 (8 documents, 14 questions; 10 answerable, 4 unsupported)",
        "generator": MODEL_NAME, "python": platform.python_version(),
        "limitations": [
            "Small hand-authored corpus, not a representative real-world evaluation.",
            "Retrieval metrics use the full corpus without scope restrictions; QA uses each case's optional scope.",
            "Expected-value containment is weaker than exact match and cannot establish factual correctness.",
            "Scope compliance may be satisfied by abstention; evaluate alongside answer and abstention metrics.",
            "Latency includes model warm-up and depends on hardware; no speed superiority is claimed.",
        ],
        "summary": summary, "cases": rows,
    }

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--top-k", type=int, default=3, choices=range(1, 11))
    args = parser.parse_args()
    self_test()
    if args.self_test:
        return
    result = evaluate(args.top_k)
    output = ROOT / "evaluation" / "results.json"
    output.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print("\n========== PHASE 8 BENCHMARK RESULTS ==========")
    print(json.dumps(result["summary"], indent=2))
    print(f"\nFull results saved: {output}")

if __name__ == "__main__":
    main()
