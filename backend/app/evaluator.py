from __future__ import annotations
import math
from typing import Any

from .chunker import build_chunks
from .corpus import EVAL_BENCHMARK_SET
from .generator import compute_faithfulness, local_extractive_synthesize
from .retriever import HybridRetriever


def _percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = min(len(ordered) - 1, max(0, math.ceil((pct / 100.0) * len(ordered)) - 1))
    return round(ordered[idx], 3)


def evaluate_configuration(
    documents: list[dict[str, Any]],
    chunk_strategy: str,
    retrieval_mode: str,
    benchmark_queries: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Run quantitative Recall@3, MRR@5, Citation Faithfulness, and latency benchmarks."""
    cases = benchmark_queries or EVAL_BENCHMARK_SET
    chunks = build_chunks(documents, strategy=chunk_strategy)
    retriever = HybridRetriever(chunks)

    recall3_hits = 0
    mrr5_total = 0.0
    faith_scores: list[float] = []
    latencies: list[float] = []
    per_query: list[dict[str, Any]] = []

    for case in cases:
        hits, latency_ms = retriever.search(case["query"], mode=retrieval_mode, top_k=5)
        latencies.append(latency_ms)

        expected_doc = case["expected_doc_id"]
        kws = [k.lower() for k in case.get("expected_keywords", [])]

        def _is_relevant(c: dict[str, Any]) -> bool:
            if c["doc_id"] != expected_doc:
                return False
            low = c["text"].lower()
            return sum(1 for k in kws if k in low) >= max(1, min(2, len(kws)))

        relevant_ranks = [i + 1 for i, c in enumerate(hits) if _is_relevant(c)]
        first_rank = relevant_ranks[0] if relevant_ranks else None
        hit_at_3 = first_rank is not None and first_rank <= 3
        rr = (1.0 / first_rank) if first_rank is not None else 0.0

        if hit_at_3:
            recall3_hits += 1
        mrr5_total += rr

        answer = local_extractive_synthesize(case["query"], hits)
        faith = compute_faithfulness(answer, hits)
        faith_scores.append(faith["score"])

        per_query.append(
            {
                "id": case["id"],
                "category": case.get("category", "core"),
                "query": case["query"],
                "expected_doc_id": expected_doc,
                "hit_at_3": hit_at_3,
                "first_hit_rank": first_rank,
                "reciprocal_rank": round(rr, 3),
                "faithfulness": faith["score"],
                "latency_ms": latency_ms,
                "top_chunk_id": hits[0]["id"] if hits else None,
                "top_chunk_ids": [h["id"] for h in hits[:3]],
                "expected_keywords": kws,
            }
        )

    n = max(1, len(cases))
    return {
        "chunk_strategy": chunk_strategy,
        "retrieval_mode": retrieval_mode,
        "chunk_count": len(chunks),
        "query_count": len(cases),
        "recall_at_3": round(recall3_hits / n, 3),
        "mrr_at_5": round(mrr5_total / n, 3),
        "faithfulness": round(sum(faith_scores) / n, 3),
        "p50_ms": _percentile(latencies, 50),
        "p95_ms": _percentile(latencies, 95),
        "per_query": per_query,
    }


def run_ablation_suite(documents: list[dict[str, Any]]) -> dict[str, Any]:
    """Compare BM25, Dense SVD, and Hybrid RRF across Semantic vs Fixed chunkers."""
    configs = [
        ("semantic", "bm25"),
        ("semantic", "dense"),
        ("semantic", "hybrid_rrf"),
        ("fixed", "hybrid_rrf"),
    ]
    rows = [evaluate_configuration(documents, cs, rm) for cs, rm in configs]
    best = max(rows, key=lambda r: (r["mrr_at_5"], r["recall_at_3"], r["faithfulness"]))
    return {
        "results": rows,
        "winner": {
            "chunk_strategy": best["chunk_strategy"],
            "retrieval_mode": best["retrieval_mode"],
            "mrr_at_5": best["mrr_at_5"],
            "recall_at_3": best["recall_at_3"],
            "faithfulness": best["faithfulness"],
        },
    }
