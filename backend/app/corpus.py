from __future__ import annotations

SEED_DOCUMENTS = [
    {
        "id": "DOC-ARCH-01",
        "title": "Distributed Payment Gateway & Webhook Idempotency Spec",
        "category": "Payments & Reliability",
        "content": """# Payment Gateway & Idempotency Architecture

## 1. Idempotency Keys for Order Creation
Every payment initiation request (POST /api/payments/orders) must carry a client-generated UUIDv4 in the Idempotency-Key header. The API gateway hashes the request body with SHA-256 and stores the key alongside the HTTP response in Redis/PostgreSQL for 24 hours. Replayed requests with matching payloads return the cached order ID without creating duplicate ledger rows. Mismatched payloads under an existing key return HTTP 422 Unprocessable Entity.

## 2. Webhook Signature Verification (UPI & Cards)
Razorpay and UPI webhook callbacks arrive asynchronously at /api/webhooks/razorpay. Handlers must verify the HMAC-SHA256 digest in X-Razorpay-Signature against the raw request byte stream using constant-time comparison (hmac.compare_digest) before parsing JSON. Never mark a booking or order as CAPTURED solely from client-side checkout callbacks; authoritative settlement state changes only after server-side signature verification or direct Fetch Order API polling.

## 3. Automated Refund State Machine
Cancellations initiated before service cutoff transition orders from CAPTURED to REFUND_PENDING, enqueue an exponential-backoff refund worker (initial delay 5s, max 5 attempts), and reconcile final settlement status via UTR reference numbers. Partial refunds require explicit parent-transaction locks to prevent race conditions from concurrent operator actions.""",
    },
    {
        "id": "DOC-RAG-02",
        "title": "Production RAG Chunking & Hybrid Retrieval Handbook",
        "category": "GenAI & Search",
        "content": """# Production RAG Retrieval & Evaluation Handbook

## 1. Semantic Heading Chunking vs Fixed Window Splitting
Fixed sliding-window chunkers (e.g., 120 words with 20-word overlap) frequently slice tables, numbered requirements, and multi-sentence rules mid-thought, dropping prerequisite qualifiers. Heading-aware semantic chunking splits first on Markdown section boundaries and paragraph breaks while merging short fragments up to a target token budget (~140 words), preserving document title and section headers in chunk metadata.

## 2. Hybrid Retrieval with Reciprocal Rank Fusion (RRF)
Dense vector embeddings capture synonyms and paraphrased intent (for example matching "prevent duplicate charges" with "idempotency keys"), whereas sparse lexical models such as Okapi BM25 excel at exact identifiers, error codes (HTTP 429, ERR_CONNECTION_REFUSED), clause numbers, and acronyms (PSI, KS-test, TFLite). Combining both rankings via Reciprocal Rank Fusion score = sum(1 / (k + rank_i)) with smoothing constant k=60 consistently stabilizes top-3 recall without requiring delicate score calibration.

## 3. Citation Faithfulness & Hallucination Guardrails
A grounded synthesis pipeline scores every output sentence against retrieved context spans by measuring token/n-gram overlap and numerical consistency. Claims containing numeric thresholds or status codes absent from the cited chunks are flagged as ungrounded rather than presented as verified answers.""",
    },
    {
        "id": "DOC-MLOPS-03",
        "title": "On-Device Quantized Inference & Streaming Telemetry Monitoring",
        "category": "ML & Edge Systems",
        "content": """# Edge Inference & Streaming MLOps Runbook

## 1. Post-Training INT8 Quantization for Mobile IMU Classifiers
When deploying 50 Hz accelerometer neural networks (BCSA-Net / CNN-BiLSTM) to Android via TensorFlow Lite, INT8 full-integer quantization reduces model footprint by roughly 3.6x and keeps single-window CPU inference under 8 ms without draining battery. Live sensor streams must undergo identical Butterworth low-pass filtering, gravity alignment, and feature scaling parity as offline training data; otherwise silent covariate shift corrupts activity predictions.

## 2. Detecting Data Drift with PSI and KS-Test
Production ML pipelines monitor feature distributions between the training baseline window and the active inference window using Population Stability Index (PSI) across 10 quantile bins plus the two-sample Kolmogorov-Smirnov (KS) test. A PSI below 0.10 indicates stable distribution; PSI between 0.10 and 0.25 signals moderate drift requiring operator watch; PSI above 0.25 triggers automated retraining alerts and shadow model evaluation before promoting v2 weights.

## 3. Graceful Rollback via Immutable Model Registry
Every trained model artifact stores semantic version, training timestamp, holdout F1 score, contamination threshold, and SHA-256 digest. If production anomaly false-positive rates exceed SLA thresholds after rollout, operators can revert the active pointer to the prior validated version in one atomic registry update.""",
    },
    {
        "id": "DOC-RATE-04",
        "title": "API Rate Limiting, Backpressure & Zero-Downtime Deployment",
        "category": "Backend & Cloud",
        "content": """# Backend Traffic Control & Cloud Operations

## 1. Sliding-Window Log vs Token Bucket Rate Limiting
Token bucket limiters permit short burst traffic up to bucket capacity while enforcing a steady refill rate (for example 100 requests per minute per tenant API key), keeping memory footprint O(1) per key. Sliding-window log limiters avoid boundary-burst double-counting at minute edges by tracking exact request timestamps in sorted sets, returning HTTP 429 Too Many Requests with an accurate Retry-After header.

## 2. Dead-Letter Queues & Backpressure Handling
Background task workers consuming webhook or PDF ingestion queues separate transient network timeouts from poison-pill malformed payloads. Failed jobs retry with jittered exponential backoff up to three times before moving to a dead-letter queue (DLQ) with full stack trace and payload checksum so queue throughput never stalls.

## 3. Readiness vs Liveness Probes in Container Orchestration
Liveness probes (/health) verify only that the web worker event loop responds, preventing crash loops during temporary downstream outages. Readiness probes verify external database and model dependencies separately so load balancers drain traffic cleanly without killing healthy containers during cold database handshakes.""",
    },
    {
        "id": "DOC-SEC-05",
        "title": "Procurement Compliance Audit & Security Governance Standard",
        "category": "Governance & Security",
        "content": """# Evidence-First Compliance & Security Governance

## 1. Separating Documentary Evidence from Registry Proof
Audit pipelines distinguish DOCUMENT_ONLY quotes extracted from vendor PDFs against VERIFIED external registry responses (MCA21 CIN, Udyam MSME, BIS licence scope, GSTIN). A model mismatch—such as a vendor offering pump model P100X while attaching a BIS certificate covering only P100—creates a CONFLICT state requiring explicit human officer resolution rather than automated approval.

## 2. Constant-Time Session Signing & Path Traversal Guards
Session cookies and webhook secrets are verified using HMAC-SHA256 digests without storing plaintext secrets in repository configs or logs. Archive ingestion routines unpacking ZIP uploads must normalize every member path and assert containment inside the sandbox directory to prevent ZipSlip path traversal overwrites outside extraction roots.""",
    },
]

EVAL_BENCHMARK_SET = [
    {
        "id": "Q-01",
        "query": "How do you prevent duplicate payment orders when a client retries a checkout request?",
        "expected_doc_id": "DOC-ARCH-01",
        "expected_keywords": ["idempotency-key", "sha-256", "uuidv4", "422"],
    },
    {
        "id": "Q-02",
        "query": "When should a Razorpay UPI callback mark a booking as captured?",
        "expected_doc_id": "DOC-ARCH-01",
        "expected_keywords": ["hmac-sha256", "x-razorpay-signature", "captured", "compare_digest"],
    },
    {
        "id": "Q-03",
        "query": "Why does fixed sliding-window chunking hurt structured technical documents?",
        "expected_doc_id": "DOC-RAG-02",
        "expected_keywords": ["slice", "heading-aware", "tables", "metadata"],
    },
    {
        "id": "Q-04",
        "query": "What smoothing formula combines sparse BM25 and dense cosine rankings without calibration?",
        "expected_doc_id": "DOC-RAG-02",
        "expected_keywords": ["reciprocal rank fusion", "k=60", "bm25", "rank"],
    },
    {
        "id": "Q-05",
        "query": "What latency and compression benefits does INT8 quantization provide for Android 50 Hz IMU models?",
        "expected_doc_id": "DOC-MLOPS-03",
        "expected_keywords": ["3.6x", "8 ms", "tflite", "butterworth"],
    },
    {
        "id": "Q-06",
        "query": "Which PSI thresholds indicate stable features versus critical covariate drift requiring retraining?",
        "expected_doc_id": "DOC-MLOPS-03",
        "expected_keywords": ["0.10", "0.25", "kolmogorov-smirnov", "retraining"],
    },
    {
        "id": "Q-07",
        "query": "How does a sliding-window log rate limiter prevent boundary bursts compared to token buckets?",
        "expected_doc_id": "DOC-RATE-04",
        "expected_keywords": ["429", "retry-after", "timestamps", "burst"],
    },
    {
        "id": "Q-08",
        "query": "Why should liveness probes not fail when a downstream database handshake is slow?",
        "expected_doc_id": "DOC-RATE-04",
        "expected_keywords": ["liveness", "readiness", "crash loops", "/health"],
    },
    {
        "id": "Q-09",
        "query": "What happens when an offered equipment model P100X differs from the BIS licence model P100?",
        "expected_doc_id": "DOC-SEC-05",
        "expected_keywords": ["p100x", "conflict", "document_only", "officer"],
    },
    {
        "id": "Q-10",
        "query": "How are ZIP uploads protected against ZipSlip directory traversal attacks?",
        "expected_doc_id": "DOC-SEC-05",
        "expected_keywords": ["zipslip", "normalize", "containment", "traversal"],
    },
]
