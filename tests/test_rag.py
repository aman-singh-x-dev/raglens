from __future__ import annotations
import sys
from pathlib import Path

import pymupdf
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))

from app import main  # noqa: E402
from app.chunker import build_chunks  # noqa: E402
from app.corpus import EVAL_BENCHMARK_SET  # noqa: E402
from app.evaluator import evaluate_configuration  # noqa: E402
from app.generator import compute_faithfulness, local_extractive_synthesize  # noqa: E402
from app.store import init_db, list_documents, reset_corpus  # noqa: E402

init_db()
client = TestClient(main.app)


def test_chunking_strategies_and_corpus():
    reset_corpus()
    docs = list_documents()
    assert len(docs) == 5
    sem = build_chunks(docs, "semantic")
    fix = build_chunks(docs, "fixed")
    assert len(sem) >= 15
    assert len(fix) >= 15
    assert all(c["strategy"] == "semantic" for c in sem)
    assert all(c["strategy"] == "fixed" for c in fix)


def test_hybrid_rrf_retrieval_and_benchmark_metrics():
    reset_corpus()
    docs = list_documents()
    hyb = evaluate_configuration(docs, "semantic", "hybrid_rrf")
    bm25 = evaluate_configuration(docs, "semantic", "bm25")
    dense = evaluate_configuration(docs, "semantic", "dense")
    fixed_hyb = evaluate_configuration(docs, "fixed", "hybrid_rrf")

    n_queries = len(EVAL_BENCHMARK_SET)
    assert n_queries == 20
    assert bm25["query_count"] == n_queries and dense["query_count"] == n_queries
    assert hyb["recall_at_3"] >= bm25["recall_at_3"]
    assert hyb["recall_at_3"] >= dense["recall_at_3"]
    assert hyb["mrr_at_5"] > bm25["mrr_at_5"]
    assert hyb["mrr_at_5"] > dense["mrr_at_5"]
    assert hyb["mrr_at_5"] > fixed_hyb["mrr_at_5"]
    assert hyb["faithfulness"] >= 0.95
    assert hyb["p95_ms"] >= hyb["p50_ms"] >= 0.0
    assert bm25["recall_at_3"] < 1.0 or dense["recall_at_3"] < 1.0


def test_faithfulness_flags_ungrounded_numbers_and_handles_citations():
    chunks = [{"id": "C-1", "text": "Rated pressure threshold is 20 bar under technical clause 3.1."}]
    grounded = compute_faithfulness("Rated pressure threshold is 20 bar under technical clause 3.1.", chunks)
    cited_after_period = compute_faithfulness("Rated pressure threshold is 20 bar under technical clause 3.1. [C-1]", chunks)
    cited_before_period = compute_faithfulness("Rated pressure threshold is 20 bar under technical clause 3.1 [C-1].", chunks)
    hallucinated = compute_faithfulness("Rated pressure threshold is 999 bar with 400 volts required.", chunks)
    subtotal_mismatch = compute_faithfulness("Rated pressure threshold is 200 bar under technical clause 3.1.", chunks)

    assert grounded["score"] == 1.0
    assert cited_after_period["score"] == 1.0 and cited_after_period["total_sentences"] == 1
    assert cited_before_period["score"] == 1.0 and cited_before_period["total_sentences"] == 1
    assert hallucinated["score"] == 0.0
    assert subtotal_mismatch["score"] == 0.0

    synth = local_extractive_synthesize("What is the pressure threshold?", chunks)
    assert "[C-1]." in synth
    assert compute_faithfulness(synth, chunks)["score"] == 1.0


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
    assert qj["faithfulness"]["score"] >= 0.9

    # Validation edge cases
    assert client.post("/api/query", json={"query": "   "}).status_code == 400
    assert client.post("/api/query", json={"query": "test", "retrieval_mode": "invalid"}).status_code == 422

    ev = client.post("/api/evaluate")
    assert ev.status_code == 200
    evj = ev.json()
    assert len(evj["results"]) == 4
    assert all("per_query" in r and len(r["per_query"]) == 20 for r in evj["results"])
    assert all("category" in pq and "top_chunk_ids" in pq for pq in evj["results"][0]["per_query"])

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

    bad_up = client.post(
        "/api/corpus/upload",
        data={"title": "Bad"},
        files={"file": ("notes.exe", b"binary", "application/octet-stream")},
    )
    assert bad_up.status_code == 400

    corrupt_pdf = client.post(
        "/api/corpus/upload",
        data={"title": "Corrupt"},
        files={"file": ("corrupt.pdf", b"%PDF-not-valid-body", "application/pdf")},
    )
    assert corrupt_pdf.status_code == 400

    oversize_txt = client.post(
        "/api/corpus/upload",
        data={"title": "TooLarge"},
        files={"file": ("huge.txt", b"a" * (5 * 1024 * 1024 + 10), "text/plain")},
    )
    assert oversize_txt.status_code == 413

    csv_resp = client.get("/api/evaluations/latest.csv")
    assert csv_resp.status_code == 200
    assert "chunk_strategy,retrieval_mode" in csv_resp.text
    assert "hybrid_rrf" in csv_resp.text

    q_csv = client.get("/api/queries/export.csv")
    assert q_csv.status_code == 200
    assert q_csv.headers["content-type"].startswith("text/csv")
    assert "ts,query,mode,chunk_strategy,latency_ms,faithfulness" in q_csv.text
    assert "RRF" in q_csv.text

    filtered_evals = client.get("/api/evaluations?mode=hybrid_rrf&chunk_strategy=semantic&limit=5")
    assert filtered_evals.status_code == 200
    assert all(q["mode"] == "hybrid_rrf" and q["chunk_strategy"] == "semantic" for q in filtered_evals.json()["queries"])
    assert client.get("/api/evaluations?mode=bogus").status_code == 422

    h = client.get("/health")
    assert h.status_code == 200 and h.json()["benchmark_queries"] == 20
    single_doc = client.get("/api/corpus/DOC-RAG-02")
    assert single_doc.status_code == 200 and single_doc.json()["word_count"] > 10
    assert client.get("/api/corpus/DOC-DOES-NOT-EXIST").status_code == 404

    doc_chunks = client.get("/api/corpus/DOC-RAG-02/chunks?chunk_strategy=semantic")
    assert doc_chunks.status_code == 200 and doc_chunks.json()["count"] >= 1
    assert client.get("/api/corpus/DOC-MISSING/chunks").status_code == 404

    clr = client.delete("/api/queries")
    assert clr.status_code == 200 and clr.json()["status"] == "cleared"
    assert client.get("/api/evaluations").json()["queries"] == []

    # Uploaded document deletion protects seed benchmark docs and returns 404 when missing
    up_id = up.json()["document"]["id"]
    assert client.delete(f"/api/corpus/{up_id}").status_code == 200
    assert client.delete(f"/api/corpus/{up_id}").status_code == 404
    assert client.delete("/api/corpus/DOC-RAG-02").status_code == 400
    assert all(d["id"] != up_id for d in client.get("/api/corpus").json()["documents"])

    assert client.post("/api/corpus/reset").status_code == 200


def test_benchmark_and_stats_endpoints():
    reset_corpus()
    bm = client.get("/api/benchmark")
    assert bm.status_code == 200
    bmj = bm.json()
    assert bmj["total"] == 20
    assert sum(bmj["categories"].values()) == 20

    st = client.get("/api/stats")
    assert st.status_code == 200
    stj = st.json()
    assert stj["documents"] == 5 and stj["seed_documents"] == 5 and stj["uploaded_documents"] == 0
    assert stj["semantic_chunks"] >= 15 and stj["fixed_chunks"] >= 15


def test_chunk_fixed_guards_and_corpus_search():
    import pytest
    from app.chunker import chunk_fixed

    with pytest.raises(ValueError):
        chunk_fixed("D1", "Title", "hello world", max_words=0)
    # Overlap >= max_words is safely clamped so progress never stalls
    res = chunk_fixed("D1", "Title", "one two three four five six", max_words=3, overlap=10)
    assert len(res) >= 2 and all(c["word_count"] <= 3 for c in res)

    reset_corpus()
    sr = client.get("/api/corpus/search?q=RRF&chunk_strategy=semantic&limit=5")
    assert sr.status_code == 200
    srj = sr.json()
    assert srj["total_matches"] >= 1 and len(srj["chunks"]) <= 5
    assert client.get("/api/corpus/search?q=%20%20").status_code == 400
