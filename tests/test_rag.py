from __future__ import annotations
import sys
from pathlib import Path

import pymupdf
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))

from app import main  # noqa: E402
from app.chunker import build_chunks  # noqa: E402
from app.evaluator import evaluate_configuration  # noqa: E402
from app.generator import compute_faithfulness  # noqa: E402
from app.store import init_db, list_documents, reset_corpus  # noqa: E402

init_db()
client = TestClient(main.app)


def test_chunking_strategies_and_corpus():
    reset_corpus()
    docs = list_documents()
    assert len(docs) == 5
    sem = build_chunks(docs, "semantic")
    fix = build_chunks(docs, "fixed")
    assert len(sem) >= 10
    assert len(fix) >= 10
    assert all(c["strategy"] == "semantic" for c in sem)
    assert all(c["strategy"] == "fixed" for c in fix)


def test_hybrid_rrf_retrieval_and_benchmark_metrics():
    reset_corpus()
    docs = list_documents()
    hyb = evaluate_configuration(docs, "semantic", "hybrid_rrf")
    bm25 = evaluate_configuration(docs, "semantic", "bm25")
    dense = evaluate_configuration(docs, "semantic", "dense")

    assert hyb["recall_at_3"] >= 0.8
    assert hyb["mrr_at_5"] >= 0.75
    assert hyb["faithfulness"] >= 0.8
    assert hyb["p95_ms"] >= hyb["p50_ms"] >= 0.0
    assert bm25["query_count"] == 10 and dense["query_count"] == 10


def test_faithfulness_flags_ungrounded_numbers():
    chunks = [{"id": "C-1", "text": "Rated pressure threshold is 20 bar under technical clause 3.1."}]
    grounded = compute_faithfulness("Rated pressure threshold is 20 bar under technical clause 3.1.", chunks)
    hallucinated = compute_faithfulness("Rated pressure threshold is 999 bar with 400 volts required.", chunks)
    assert grounded["score"] == 1.0
    assert hallucinated["score"] == 0.0


def test_api_query_ablation_and_pdf_upload():
    reset_corpus()
    q = client.post(
        "/api/query",
        json={"query": "How does RRF combine BM25 and dense ranks?", "retrieval_mode": "hybrid_rrf", "chunk_strategy": "semantic"},
    )
    assert q.status_code == 200
    qj = q.json()
    assert qj["synthesis_mode"] == "LOCAL_EXTRACTIVE"
    assert qj["chunks"][0]["doc_id"] == "DOC-RAG-02"
    assert qj["faithfulness"]["score"] >= 0.5

    ev = client.post("/api/evaluate")
    assert ev.status_code == 200
    assert len(ev.json()["results"]) == 4

    doc = pymupdf.open()
    page = doc.new_page()
    page.insert_text((72, 72), "Custom Telemetry Protocol\n\nHeartbeat interval must remain under 250 milliseconds for active nodes.")
    up = client.post(
        "/api/corpus/upload",
        data={"title": "Telemetry Spec", "category": "Custom"},
        files={"file": ("telemetry.pdf", doc.tobytes(), "application/pdf")},
    )
    assert up.status_code == 200
    assert up.json()["status"] == "indexed"

    q2 = client.post("/api/query", json={"query": "What is the custom heartbeat interval?", "retrieval_mode": "hybrid_rrf"})
    assert q2.status_code == 200
    assert "250" in q2.json()["answer"]

    assert client.post("/api/corpus/reset").status_code == 200
