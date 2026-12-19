"""Reproducible retrieval benchmark for this repository's PDF corpus."""
import argparse
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

from langchain_community.document_loaders import PyPDFLoader
from langchain_community.retrievers import BM25Retriever
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from app.retrieval_ranking import adaptive_sparse_weight, fuse_rankings, select_diverse_evidence


def page_key(doc):
    return (Path(doc.metadata.get("source", "")).name, int(doc.metadata.get("page", 0)) + 1)


def rrf(sparse, dense, sparse_weight=0.5, dense_weight=0.5):
    return fuse_rankings([sparse, dense], [sparse_weight, dense_weight])


def adaptive_weight(query):
    return adaptive_sparse_weight(query)


def select_by_coverage(slot_results, limit, word_budget):
    selected, seen = [], set()
    uncovered = set(range(len(slot_results)))
    words_used = 0
    while uncovered and len(selected) < limit:
        best = None
        for slot in uncovered:
            for rank, doc in enumerate(slot_results[slot]):
                key = (doc.metadata.get("source"), doc.metadata.get("page"), doc.page_content)
                if key in seen:
                    continue
                word_count = len(doc.page_content.split())
                if words_used + word_count > word_budget:
                    continue
                choice = (1 / (rank + 1), slot, key, doc)
                if best is None or choice[0] > best[0]:
                    best = choice
                break
        if best is None:
            break
        _, slot, key, doc = best
        selected.append(doc)
        seen.add(key)
        words_used += len(doc.page_content.split())
        uncovered.remove(slot)
    for result in slot_results:
        for doc in result:
            key = (doc.metadata.get("source"), doc.metadata.get("page"), doc.page_content)
            word_count = len(doc.page_content.split())
            if key not in seen and len(selected) < limit and words_used + word_count <= word_budget:
                selected.append(doc)
                seen.add(key)
                words_used += word_count
    return selected


def ordered_baseline(slot_results, limit, word_budget):
    docs, seen = [], set()
    words_used = 0
    for results in slot_results:
        for doc in results:
            key = (doc.metadata.get("source"), doc.metadata.get("page"), doc.page_content)
            word_count = len(doc.page_content.split())
            if key not in seen and len(docs) < limit and words_used + word_count <= word_budget:
                docs.append(doc)
                seen.add(key)
                words_used += word_count
    return docs


def metrics(docs, question, k):
    relevant_by_slot = question["required_pages"]
    relevant = {(p["file"], p["page"]) for slot in relevant_by_slot for p in slot}
    ranked_pages, seen_pages = [], set()
    for doc in docs:
        key = page_key(doc)
        if key not in seen_pages:
            ranked_pages.append(key)
            seen_pages.add(key)
    top = ranked_pages[:k]
    hits = [int(p in relevant) for p in top]
    recall = len(set(top) & relevant) / max(1, len(relevant))
    reciprocal_rank = next((1 / i for i, hit in enumerate(hits, 1) if hit), 0.0)
    dcg = sum(hit / math.log2(i + 1) for i, hit in enumerate(hits, 1))
    ideal = sum(1 / math.log2(i + 1) for i in range(1, min(len(relevant), k) + 1))
    ndcg = dcg / ideal if ideal else 0.0
    slot_coverage = []
    for required in relevant_by_slot:
        pages = {(p["file"], p["page"]) for p in required}
        slot_coverage.append(bool(set(top) & pages))
    return {
        f"recall@{k}": recall,
        f"mrr@{k}": reciprocal_rank,
        f"ndcg@{k}": ndcg,
        "complete_evidence_coverage": float(all(slot_coverage)),
        "covered_subquestions": sum(slot_coverage) / max(1, len(slot_coverage)),
        "context_words": sum(len(d.page_content.split()) for d in docs),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--k", type=int, default=8, help="page-level metric cutoff")
    parser.add_argument("--max-context-docs", type=int, default=12)
    parser.add_argument("--max-context-words", type=int, default=7000)
    parser.add_argument("--output", default="benchmarks/results.json")
    args = parser.parse_args()

    pdfs = sorted((ROOT / "data").glob("*.pdf"))
    if not pdfs:
        raise SystemExit("No PDFs found under data/.")
    pages = []
    for pdf in pdfs:
        pages.extend(PyPDFLoader(str(pdf)).load())
    chunks = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=150).split_documents(pages)
    bm25 = BM25Retriever.from_documents(chunks)
    bm25.k = args.k
    embedding = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
    # No persistent directory: each benchmark run builds a clean index.
    vector_db = Chroma.from_documents(chunks, embedding=embedding)
    dense = vector_db.as_retriever(search_kwargs={"k": args.k})
    questions = json.loads((ROOT / "benchmarks" / "questions.json").read_text(encoding="utf-8"))
    rows = []
    for question in questions:
        bm25_slots, dense_slots, fixed_slots, adaptive_slots = [], [], [], []
        for query in question["subquestions"]:
            sparse = bm25.invoke(query)
            semantic = dense.invoke(query)
            bm25_slots.append(sparse)
            dense_slots.append(semantic)
            fixed_slots.append(rrf(sparse, semantic))
            sw = adaptive_weight(query)
            adaptive_slots.append(rrf(sparse, semantic, sw, 1 - sw))
        methods = {
            "bm25": ordered_baseline(bm25_slots, args.max_context_docs, args.max_context_words),
            "dense": ordered_baseline(dense_slots, args.max_context_docs, args.max_context_words),
            "fixed_rrf": ordered_baseline(fixed_slots, args.max_context_docs, args.max_context_words),
            "adaptive_rrf": ordered_baseline(adaptive_slots, args.max_context_docs, args.max_context_words),
            "fixed_rrf_coverage": select_by_coverage(fixed_slots, args.max_context_docs, args.max_context_words),
            "adaptive_coverage": select_by_coverage(adaptive_slots, args.max_context_docs, args.max_context_words),
            "adaptive_diverse": select_diverse_evidence(
                adaptive_slots, args.max_context_docs, args.max_context_words
            ),
        }
        for method, docs in methods.items():
            rows.append({"id": question["id"], "method": method, **metrics(docs, question, args.k)})
        print(f"Finished {question['id']}")

    methods = sorted({r["method"] for r in rows})
    summary = {}
    fields = [f"recall@{args.k}", f"mrr@{args.k}", f"ndcg@{args.k}", "complete_evidence_coverage", "covered_subquestions", "context_words"]
    for method in methods:
        group = [r for r in rows if r["method"] == method]
        summary[method] = {field: round(sum(r[field] for r in group) / len(group), 4) for field in fields}
    result = {"dataset": str((ROOT / "benchmarks" / "questions.json").relative_to(ROOT)), "query_count": len(questions), "k": args.k, "max_context_docs": args.max_context_docs, "max_context_words": args.max_context_words, "summary": summary, "per_question": rows}
    output = ROOT / args.output
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    print(f"Detailed results: {output}")


if __name__ == "__main__":
    main()
