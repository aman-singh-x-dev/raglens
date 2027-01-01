# RagLens — Hybrid RAG & LLM Evaluation Workbench (`rag-eval-bench`)

**Live Demo:** [raglens-lbbm.onrender.com](https://raglens-lbbm.onrender.com) · **Repository:** [github.com/aman-singh-x-dev/raglens](https://github.com/aman-singh-x-dev/raglens)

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

## API Reference

| Endpoint | Method | Purpose |
| :--- | :--- | :--- |
| `/health` | `GET` | Liveness, corpus count, synthesis mode, and benchmark stats |
| `/api/corpus` | `GET` | List indexed documents and chunks (`?chunk_strategy=semantic\|fixed`) |
| `/api/corpus/{doc_id}` | `GET` | Inspect a single indexed document by ID |
| `/api/corpus/search` | `GET` | Keyword search across chunks (`?q=&chunk_strategy=&limit=`) |
| `/api/corpus/upload` | `POST` | Upload & index `.pdf`, `.md`, or `.txt` (5 MB limit) |
| `/api/corpus/{doc_id}` | `DELETE` | Delete user-uploaded document (protects seed benchmark docs) |
| `/api/corpus/reset` | `POST` | Restore the 5-document default benchmark corpus |
| `/api/query` | `POST` | Run retrieval (`bm25`, `dense`, `hybrid_rrf`) with cited answer & faithfulness |
| `/api/evaluate` | `POST` | Run 20-query ablation suite across chunkers and retrievers |
| `/api/evaluations` | `GET` | Fetch runs & filtered query logs (`?mode=&chunk_strategy=&limit=`) |
| `/api/evaluations/latest.csv` | `GET` | Download latest ablation matrix as CSV |
| `/api/queries/export.csv` | `GET` | Download query history and faithfulness logs as CSV |
| `/api/corpus/{doc_id}/chunks` | `GET` | Inspect chunks generated for a single document |
| `/api/queries` | `DELETE` | Clear logged query history (preserves corpus & eval runs) |

## Pipeline Flow

```text
Document (.pdf / .md / .txt)
  -> Semantic Heading or Fixed-Window Chunker
  -> Sparse Okapi BM25 + Dense TF-IDF/SVD Cosine
  -> Reciprocal Rank Fusion (k=60)
  -> Extractive Grounded Answer (or Gemini API)
  -> Sentence-Level Citation Faithfulness Check
```

## Benchmark Metrics

| Metric | Definition |
| :--- | :--- |
| `Recall@3` | Fraction of queries whose gold document appears in the top 3 retrieved chunks |
| `MRR@5` | Mean reciprocal rank of the first relevant chunk within the top 5 hits |
| `Citation Faithfulness` | Share of synthesized answer sentences grounded in retrieved tokens and numbers |
| `p50 / p95` | Median and 95th-percentile retrieval latency (milliseconds) |

## Offline Mode & Troubleshooting

- **No Gemini API key?** Synthesis automatically falls back to `LOCAL_EXTRACTIVE`, grounding every cited sentence against retrieved chunks.
- **Upload rejected (`400` / `413`)?** Only `.pdf`, `.md`, and `.txt` files up to `5 MB` with extractable text (`>= 25` characters) are indexed.
- **Resetting test uploads:** Call `POST /api/corpus/reset` or delete individual uploads via `DELETE /api/corpus/{doc_id}` (seed docs stay protected).
