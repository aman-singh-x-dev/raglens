from __future__ import annotations
import csv
import io
import uuid
from pathlib import Path

from typing import Literal

from dotenv import load_dotenv
from fastapi import FastAPI, File, Form, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, Response
from pydantic import BaseModel, Field

load_dotenv()

from .chunker import build_chunks, extract_text_from_upload
from .corpus import EVAL_BENCHMARK_SET
from .evaluator import run_ablation_suite
from .generator import AnswerSynthesizer
from .retriever import HybridRetriever
from .store import (
    add_document,
    clear_query_logs,
    delete_document,
    init_db,
    list_documents,
    list_eval_runs,
    list_query_logs,
    log_query,
    reset_corpus,
    save_eval_run,
)

ROOT = Path(__file__).resolve().parents[2]
FRONT = ROOT / "frontend"

app = FastAPI(
    title="RagLens — Hybrid RAG & Evaluation Workbench",
    version="1.0.0",
    description="BM25 + Dense SVD Cosine + Reciprocal Rank Fusion RAG engine with quantitative Recall@K, MRR, and Citation Faithfulness benchmarking",
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)
init_db()
synthesizer = AnswerSynthesizer()


class QueryRequest(BaseModel):
    query: str
    retrieval_mode: Literal["bm25", "dense", "hybrid_rrf"] = "hybrid_rrf"
    chunk_strategy: Literal["semantic", "fixed"] = "semantic"
    top_k: int = Field(default=4, ge=1, le=8)


@app.get("/health")
def health():
    docs = list_documents()
    return {
        "status": "ok",
        "documents": len(docs),
        "benchmark_queries": len(EVAL_BENCHMARK_SET),
        "eval_runs": len(list_eval_runs(limit=50)),
        "gemini_enabled": synthesizer.enabled,
        "model": synthesizer.model if synthesizer.enabled else "LOCAL_EXTRACTIVE",
    }


@app.get("/")
def root():
    return FileResponse(FRONT / "index.html")


@app.get("/api/corpus")
def get_corpus(chunk_strategy: str = Query("semantic", pattern="^(semantic|fixed)$")):
    docs = list_documents()
    chunks = build_chunks(docs, strategy=chunk_strategy)
    return {
        "documents": docs,
        "chunks": chunks,
        "stats": {
            "document_count": len(docs),
            "chunk_count": len(chunks),
            "chunk_strategy": chunk_strategy,
            "benchmark_queries": len(EVAL_BENCHMARK_SET),
        },
    }


@app.get("/api/corpus/search")
def search_corpus_chunks(
    q: str = Query(..., min_length=1, max_length=200),
    chunk_strategy: str = Query("semantic", pattern="^(semantic|fixed)$"),
    limit: int = Query(10, ge=1, le=50),
):
    """Case-insensitive keyword search across indexed chunks."""
    needle = q.strip().lower()
    if not needle:
        raise HTTPException(400, "Search query cannot be empty")
    chunks = build_chunks(list_documents(), strategy=chunk_strategy)
    matches = [
        c
        for c in chunks
        if needle in c["text"].lower() or needle in c["section"].lower() or needle in c["doc_title"].lower()
    ]
    return {"query": q.strip(), "chunk_strategy": chunk_strategy, "total_matches": len(matches), "chunks": matches[:limit]}


@app.get("/api/corpus/{doc_id}")
def get_document(doc_id: str):
    """Fetch a single indexed document and word count by ID."""
    for doc in list_documents():
        if doc["id"] == doc_id:
            return {**doc, "word_count": len(doc["content"].split())}
    raise HTTPException(404, f"Document not found: {doc_id}")


@app.get("/api/corpus/{doc_id}/chunks")
def get_document_chunks(doc_id: str, chunk_strategy: str = Query("semantic", pattern="^(semantic|fixed)$")):
    """Inspect generated chunks for a single document under the chosen chunking strategy."""
    docs = [d for d in list_documents() if d["id"] == doc_id]
    if not docs:
        raise HTTPException(404, f"Document not found: {doc_id}")
    chunks = build_chunks(docs, strategy=chunk_strategy)
    return {"doc_id": doc_id, "chunk_strategy": chunk_strategy, "count": len(chunks), "chunks": chunks}


@app.post("/api/corpus/upload")
async def upload_document(
    file: UploadFile = File(...),
    title: str = Form(""),
    category: str = Form("Uploaded"),
):
    if not file.filename or not file.filename.lower().endswith((".txt", ".md", ".pdf")):
        raise HTTPException(400, "Supported document types: .txt, .md, .pdf")
    raw = await file.read()
    if len(raw) > 5 * 1024 * 1024:
        raise HTTPException(413, "Document exceeds 5 MB upload limit")
    try:
        text = extract_text_from_upload(file.filename, raw).strip()
    except Exception as ex:
        raise HTTPException(400, f"Could not parse uploaded file: {ex}")
    if len(text) < 25:
        raise HTTPException(400, "Uploaded document contained insufficient extractable text")
    doc_id = f"DOC-UP-{uuid.uuid4().hex[:6].upper()}"
    clean_title = title.strip() or Path(file.filename).stem.replace("_", " ").replace("-", " ")
    saved = add_document(doc_id, clean_title, category.strip() or "Uploaded", text)
    return {"status": "indexed", "document": saved}


@app.post("/api/corpus/reset")
def corpus_reset():
    count = reset_corpus()
    return {"status": "reset", "documents": count}


@app.delete("/api/corpus/{doc_id}")
def remove_document(doc_id: str):
    result = delete_document(doc_id)
    if result == "not_found":
        raise HTTPException(404, f"Document not found: {doc_id}")
    if result == "seed_protected":
        raise HTTPException(400, "Seed benchmark documents cannot be deleted individually")
    return {"status": "deleted", "doc_id": doc_id}


@app.post("/api/query")
def run_query(payload: QueryRequest):
    q = payload.query.strip()
    if not q:
        raise HTTPException(400, "Query cannot be empty")
    strategy = payload.chunk_strategy if payload.chunk_strategy in ("semantic", "fixed") else "semantic"
    mode = payload.retrieval_mode if payload.retrieval_mode in ("bm25", "dense", "hybrid_rrf") else "hybrid_rrf"
    top_k = max(1, min(8, payload.top_k))

    docs = list_documents()
    chunks = build_chunks(docs, strategy=strategy)
    retriever = HybridRetriever(chunks)
    hits, latency_ms = retriever.search(q, mode=mode, top_k=top_k)
    gen = synthesizer.generate(q, hits)

    log_query(q, mode, strategy, latency_ms, gen["faithfulness"]["score"])
    return {
        "query": q,
        "retrieval_mode": mode,
        "chunk_strategy": strategy,
        "latency_ms": latency_ms,
        "answer": gen["answer"],
        "synthesis_mode": gen["mode"],
        "faithfulness": gen["faithfulness"],
        "chunks": hits,
    }


@app.post("/api/evaluate")
def run_evaluation():
    docs = list_documents()
    suite = run_ablation_suite(docs)
    save_eval_run(suite)
    return suite


@app.get("/api/benchmark")
def get_benchmark():
    """Expose the curated ground-truth evaluation queries and category breakdown."""
    categories: dict[str, int] = {}
    for item in EVAL_BENCHMARK_SET:
        cat = item.get("category", "general")
        categories[cat] = categories.get(cat, 0) + 1
    return {"total": len(EVAL_BENCHMARK_SET), "categories": categories, "queries": EVAL_BENCHMARK_SET}


@app.get("/api/stats")
def get_stats():
    """Return high-level corpus, chunk, query log, and evaluation run counts."""
    docs = list_documents()
    seed_count = sum(1 for d in docs if d.get("is_seed"))
    return {
        "documents": len(docs),
        "seed_documents": seed_count,
        "uploaded_documents": len(docs) - seed_count,
        "semantic_chunks": len(build_chunks(docs, strategy="semantic")),
        "fixed_chunks": len(build_chunks(docs, strategy="fixed")),
        "benchmark_queries": len(EVAL_BENCHMARK_SET),
        "eval_runs": len(list_eval_runs(limit=200)),
        "query_logs": len(list_query_logs(limit=200)),
    }


@app.get("/api/evaluations")
def get_evaluations(
    mode: str | None = Query(None, pattern="^(bm25|dense|hybrid_rrf)$"),
    chunk_strategy: str | None = Query(None, pattern="^(semantic|fixed)$"),
    limit: int = Query(25, ge=1, le=200),
):
    logs = list_query_logs(limit=200)
    if mode:
        logs = [r for r in logs if r.get("mode") == mode]
    if chunk_strategy:
        logs = [r for r in logs if r.get("chunk_strategy") == chunk_strategy]
    return {"runs": list_eval_runs(), "queries": logs[:limit]}


@app.get("/api/evaluations/latest.csv")
def export_latest_eval_csv():
    runs = list_eval_runs(limit=1)
    suite = runs[0] if runs else run_ablation_suite(list_documents())
    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerow(["chunk_strategy", "retrieval_mode", "chunk_count", "recall_at_3", "mrr_at_5", "faithfulness", "p50_ms", "p95_ms"])
    for row in suite.get("results", []):
        writer.writerow(
            [
                row["chunk_strategy"],
                row["retrieval_mode"],
                row["chunk_count"],
                row["recall_at_3"],
                row["mrr_at_5"],
                row["faithfulness"],
                row["p50_ms"],
                row["p95_ms"],
            ]
        )
    return Response(
        content=buf.getvalue(),
        media_type="text/csv",
        headers={"Content-Disposition": "attachment; filename=raglens_ablation_results.csv"},
    )


@app.delete("/api/queries")
def delete_query_logs():
    """Clear stored query history logs while preserving corpus and benchmark runs."""
    removed = clear_query_logs()
    return {"status": "cleared", "removed": removed}


@app.get("/api/queries/export.csv")
def export_query_logs_csv():
    """Export recent RAG query history and faithfulness metrics as CSV."""
    logs = list_query_logs()
    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerow(["ts", "query", "mode", "chunk_strategy", "latency_ms", "faithfulness"])
    for row in logs:
        writer.writerow(
            [
                row.get("ts", ""),
                row.get("query", ""),
                row.get("mode", ""),
                row.get("chunk_strategy", ""),
                row.get("latency_ms", ""),
                row.get("faithfulness", ""),
            ]
        )
    return Response(
        content=buf.getvalue(),
        media_type="text/csv",
        headers={"Content-Disposition": "attachment; filename=raglens_query_logs.csv"},
    )
