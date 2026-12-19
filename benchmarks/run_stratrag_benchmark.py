"""Compare sparse, dense, hybrid, and cross-encoder retrieval on StratRAG."""
import argparse
import json
import math
import random
import sys
from pathlib import Path

from rank_bm25 import BM25Okapi
from sentence_transformers import CrossEncoder, SentenceTransformer

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from app.retrieval_ranking import adaptive_sparse_weight, fuse_rankings
DEFAULT_DATA = ROOT / "benchmarks" / "data" / "stratrag_validation.jsonl"
RERANKER = "cross-encoder/ms-marco-MiniLM-L-6-v2"


def normalize(scores):
    low, high = min(scores), max(scores)
    if math.isclose(high, low):
        return [0.0] * len(scores)
    return [(score - low) / (high - low) for score in scores]


def ranking_metrics(ranking, gold_ids, cutoff=5):
    gold = set(gold_ids)
    top = ranking[:cutoff]
    hits = [1 if doc_id in gold else 0 for doc_id in top]
    recall = sum(hits) / max(1, len(gold))
    reciprocal_rank = next((1 / rank for rank, hit in enumerate(hits, 1) if hit), 0.0)
    dcg = sum(hit / math.log2(rank + 1) for rank, hit in enumerate(hits, 1))
    ideal_hits = min(len(gold), cutoff)
    idcg = sum(1 / math.log2(rank + 1) for rank in range(1, ideal_hits + 1))
    return recall, reciprocal_rank, dcg / idcg if idcg else 0.0


def bootstrap_mean_ci(values, seed=19, samples=1000):
    rng = random.Random(seed)
    means = [sum(rng.choices(values, k=len(values))) / len(values) for _ in range(samples)]
    means.sort()
    return [round(means[int(0.025 * samples)], 4), round(means[int(0.975 * samples)], 4)]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default=str(DEFAULT_DATA))
    parser.add_argument("--max-rows", type=int, default=0, help="0 uses every row in the selected split")
    parser.add_argument("--candidate-count", type=int, default=10, help="first-stage candidates sent to cross-encoder")
    parser.add_argument("--reranker-model", default=RERANKER)
    parser.add_argument("--output", default="benchmarks/results_stratrag.json")
    args = parser.parse_args()
    data_path = Path(args.data)
    if not data_path.is_file():
        raise SystemExit(f"Dataset not found: {data_path}. First run: python benchmarks/download_stratrag.py")
    rows = [json.loads(line) for line in data_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if args.max_rows:
        rows = rows[:args.max_rows]
    if not rows:
        raise SystemExit("The selected JSONL file contains no benchmark rows.")

    all_docs = {}
    for row in rows:
        for doc in row["doc_pool"]:
            all_docs[doc["doc_id"]] = doc["text"]
    print(f"Embedding {len(all_docs):,} unique passages from {len(rows):,} questions...")
    encoder = SentenceTransformer("all-MiniLM-L6-v2")
    doc_ids = list(all_docs)
    doc_vectors = encoder.encode(
        [all_docs[doc_id] for doc_id in doc_ids],
        batch_size=64,
        show_progress_bar=True,
        normalize_embeddings=True,
        convert_to_numpy=True,
    )
    doc_vector_by_id = {doc_id: doc_vectors[i] for i, doc_id in enumerate(doc_ids)}
    queries = encoder.encode(
        [row["query"] for row in rows],
        batch_size=64,
        show_progress_bar=True,
        normalize_embeddings=True,
        convert_to_numpy=True,
    )
    cross_encoder = CrossEncoder(args.reranker_model)
    metric_rows = []
    for row_number, (row, query_vector) in enumerate(zip(rows, queries), start=1):
        pool = row["doc_pool"]
        ids = [doc["doc_id"] for doc in pool]
        texts = [doc["text"] for doc in pool]
        gold_ids = [ids[i] for i in row["gold_doc_indices"]]
        bm25_model = BM25Okapi([text.lower().split() for text in texts])
        bm25_raw = list(bm25_model.get_scores(row["query"].lower().split()))
        dense_raw = [float(query_vector @ doc_vector_by_id[doc_id]) for doc_id in ids]
        bm25_order = [ids[i] for i in sorted(range(len(ids)), key=lambda i: bm25_raw[i], reverse=True)]
        dense_order = [ids[i] for i in sorted(range(len(ids)), key=lambda i: dense_raw[i], reverse=True)]
        adaptive_weight = adaptive_sparse_weight(row["query"])
        fixed_rrf_order = fuse_rankings([bm25_order, dense_order], [0.5, 0.5], key=lambda x: x)
        adaptive_rrf_order = fuse_rankings(
            [bm25_order, dense_order], [adaptive_weight, 1 - adaptive_weight], key=lambda x: x
        )
        bm25_normalized, dense_normalized = normalize(bm25_raw), normalize(dense_raw)
        minmax_order = [
            ids[i]
            for i in sorted(range(len(ids)), key=lambda i: 0.5 * bm25_normalized[i] + 0.5 * dense_normalized[i], reverse=True)
        ]
        rerank_pool = fixed_rrf_order[: min(args.candidate_count, len(ids))]
        cross_scores = cross_encoder.predict(
            [(row["query"], all_docs[doc_id]) for doc_id in rerank_pool],
            show_progress_bar=False,
        )
        reranked = sorted(zip(cross_scores, rerank_pool), key=lambda item: float(item[0]), reverse=True)
        remaining = [doc_id for doc_id in fixed_rrf_order if doc_id not in set(rerank_pool)]
        cross_order = [doc_id for _, doc_id in reranked] + remaining
        random_order = ids.copy()
        random.Random(str(row["id"])).shuffle(random_order)
        rankings = {
            "random": random_order,
            "bm25": bm25_order,
            "dense_minilm": dense_order,
            "paper_hybrid_minmax": minmax_order,
            "project_rrf": fixed_rrf_order,
            "adaptive_rrf": adaptive_rrf_order,
            "rrf_cross_encoder": cross_order,
        }
        question_type = row.get("metadata", {}).get("question_type", "unknown")
        complete_at_2 = lambda ranking: float(set(ranking[:2]) >= set(gold_ids))
        for method, ranking in rankings.items():
            recall5, mrr, ndcg5 = ranking_metrics(ranking, gold_ids, 5)
            recall2, _, _ = ranking_metrics(ranking, gold_ids, 2)
            metric_rows.append({
                "id": row["id"],
                "question_type": question_type,
                "method": method,
                "recall@1": ranking_metrics(ranking, gold_ids, 1)[0],
                "recall@2": recall2,
                "recall@5": recall5,
                "complete_gold@2": complete_at_2(ranking),
                "mrr": mrr,
                "ndcg@5": ndcg5,
            })
        if row_number % 25 == 0 or row_number == len(rows):
            print(f"Ranked {row_number:,}/{len(rows):,} questions")

    metric_names = ["recall@1", "recall@2", "recall@5", "complete_gold@2", "mrr", "ndcg@5"]
    methods = sorted({r["method"] for r in metric_rows})
    summary = {}
    for method in methods:
        group = [r for r in metric_rows if r["method"] == method]
        summary[method] = {
            name: round(sum(r[name] for r in group) / len(group), 4)
            for name in metric_names
        }
        summary[method]["recall@2_95ci"] = bootstrap_mean_ci([r["recall@2"] for r in group])
    by_type = {}
    for question_type in sorted({r["question_type"] for r in metric_rows}):
        by_type[question_type] = {}
        for method in methods:
            group = [r for r in metric_rows if r["method"] == method and r["question_type"] == question_type]
            if group:
                by_type[question_type][method] = {
                    name: round(sum(r[name] for r in group) / len(group), 4)
                    for name in ("recall@2", "complete_gold@2", "mrr", "ndcg@5")
                }
    result = {
        "dataset": "StratRAG validation",
        "dataset_path": str(data_path),
        "question_count": len(rows),
        "candidate_pool_size": 15,
        "cross_encoder_model": args.reranker_model,
        "cross_encoder_candidate_count": args.candidate_count,
        "summary": summary,
        "by_question_type": by_type,
        "per_question": metric_rows,
    }
    output = Path(args.output)
    if not output.is_absolute():
        output = ROOT / output
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    print(f"Detailed results: {output}")


if __name__ == "__main__":
    main()
