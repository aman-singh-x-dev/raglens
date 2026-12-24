# Hybrid RAG & LLM Evaluation Workbench (`rag-eval-bench`)

Retrieval-Augmented Generation & quantitative RAG ablation bench comparing **Okapi BM25**, **Dense TF-IDF + SVD Cosine Similarity**, and **Reciprocal Rank Fusion (RRF)** across semantic heading vs. fixed-window chunking.

## Core Capabilities

- **Chunking Ablation (`backend/app/chunker.py`):** Compares Markdown/heading-aware semantic splitting against sliding-window fixed chunking, plus `.pdf`, `.md`, and `.txt` ingestion via PyMuPDF.
- **Hybrid Retrieval (`backend/app/retriever.py`):** Runs sparse Okapi BM25 (`k1=1.5, b=0.75`), dense semantic projection (`TruncatedSVD` + L2-normalized cosine similarity), and Reciprocal Rank Fusion (`1 / (60 + rank)`), surfacing exact per-chunk ranks and component scores.
- **Grounded Synthesis & Faithfulness Scoring (`backend/app/generator.py`):** Synthesizes cited answers offline via extractive sentence grounding (or optional Gemini 2.5 Flash) and scores sentence-level token + numeric grounding (`Citation Faithfulness`).
- **Benchmark & Latency Suite (`backend/app/evaluator.py`):** Measures `Recall@3`, `MRR@5`, `Citation Faithfulness`, `p50`, and `p95` query latency across 20 curated engineering ground-truth questions (core, exact lookup, morphological paraphrase, and cross-concept) and stores benchmark history with per-query breakdown in SQLite.

## Run Locally

```bash
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r backend/requirements.txt
python -m uvicorn app.main:app --app-dir backend --host 127.0.0.1 --port 8000 --reload
```

Run tests:
```bash
pytest -v
```
