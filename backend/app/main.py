from __future__ import annotations
import uuid
from pathlib import Path

from typing import Literal

from dotenv import load_dotenv
from fastapi import FastAPI, File, Form, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

load_dotenv()

from .chunker import build_chunks, extract_text_from_upload
from .corpus import EVAL_BENCHMARK_SET
from .evaluator import run_ablation_suite
from .generator import AnswerSynthesizer
from .retriever import HybridRetriever
from .store import (
    add_document,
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


@app.post("/api/corpus/upload")
async def upload_document(
    file: UploadFile = File(...),
    title: str = Form(""),
    category: str = Form("Uploaded"),
):
    if not file.filename or not file.filename.lower().endswith((".txt", ".md", ".pdf")):
        raise HTTPException(400, "Supported document types: .txt, .md, .pdf")
    raw = await file.read()
    text = extract_text_from_upload(file.filename, raw).strip()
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


@app.get("/api/evaluations")
def get_evaluations():
    return {"runs": list_eval_runs(), "queries": list_query_logs()}
