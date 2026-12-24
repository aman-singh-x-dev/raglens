from __future__ import annotations

SEED_DOCUMENTS = [
    {
        "id": "DOC-ARCH-01",
        "title": "Distributed Payment Gateway & Webhook Idempotency Spec",
        "category": "Payments & Reliability",
        "content": """# Payment Gateway & Idempotency Architecture

## 1. Idempotency Keys for Order Creation
Every payment initiation request (POST /api/payments/orders) must carry a client-generated UUIDv4 in the Idempotency-Key header. Under Clause 1.4, the API gateway hashes the request body with SHA-256 and stores the key alongside the HTTP response in Redis/PostgreSQL for a 24-hour TTL. Replayed requests with matching payloads return the cached order ID without creating duplicate ledger rows. Mismatched payloads under an existing key raise ERR_IDEMPOTENCY_CONFLICT and return HTTP 422 Unprocessable Entity.

## 2. Webhook Signature Verification (UPI & Cards)
Razorpay and UPI webhook callbacks arrive asynchronously at /api/webhooks/razorpay. Handlers must verify the HMAC-SHA256 digest in X-Razorpay-Signature against the raw request byte stream using constant-time comparison (hmac.compare_digest) before parsing JSON, rejecting invalid digests with ERR_WEBHOOK_SIG_INVALID (HTTP 401). Never mark a booking or order as CAPTURED solely from client-side checkout callbacks; authoritative settlement state changes only after server-side signature verification or direct Fetch Order API polling.

## 3. Automated Refund State Machine
Cancellations initiated before service cutoff transition orders from CAPTURED to REFUND_PENDING, enqueue an exponential-backoff refund worker (initial delay 5s, max 5 attempts), and reconcile final settlement status via UTR reference numbers. Exhausted retries route to REFUND_FAILED_DLQ for manual triage. Partial refunds require explicit parent-transaction advisory locks under Clause 3.2 to prevent race conditions from concurrent operator actions.

## 4. Dual-Ledger Reconciliation & Settlement Cutoffs
Nightly clearing batches execute at 23:30 UTC comparing gateway settlement ledgers against bank UTR payout reports. When aggregate totals diverge by more than 1 paisa, the reconciliation daemon emits ERR_LEDGER_DRIFT_DETECTED and places an automated hold on merchant payouts until discrepancies resolve.""",
    },
    {
        "id": "DOC-RAG-02",
        "title": "Production RAG Chunking & Hybrid Retrieval Handbook",
        "category": "GenAI & Search",
        "content": """# Production RAG Retrieval & Evaluation Handbook

## 1. Semantic Heading Chunking vs Fixed Window Splitting
Fixed sliding-window chunkers (e.g., 95 words with 20-word overlap) frequently slice tables, numbered requirements, and multi-sentence rules mid-thought, dropping prerequisite qualifiers. Heading-aware semantic chunking splits first on Markdown section boundaries and paragraph breaks while merging short fragments up to a target token budget (~135 words), preserving document title and section headers in chunk metadata under Clause 1.2.

## 2. Hybrid Retrieval with Reciprocal Rank Fusion (RRF)
Dense vector embeddings capture synonyms, morphological variations, and paraphrased intent (for example matching duplicate-billing prevention with idempotency keys), whereas sparse lexical models such as Okapi BM25 excel at exact identifiers, error codes (HTTP 429, ERR_CONNECTION_REFUSED), clause numbers, and acronyms (PSI, KS-test, TFLite). Combining both rankings via Reciprocal Rank Fusion score = sum(1 / (k + rank_i)) with smoothing constant k=60 consistently stabilizes top-3 recall without requiring delicate score calibration.

## 3. Citation Faithfulness & Hallucination Guardrails
A grounded synthesis pipeline scores every output sentence against retrieved context spans by measuring token overlap and exact numeric consistency. Claims containing numeric thresholds or status codes absent from the cited chunks are flagged as UNGROUNDED_NUMERIC_CLAIM rather than presented as verified answers.

## 4. Benchmark Design: Lexical, Dense & Cross-Concept Queries
Rigorous RAG evaluation separates exact identifier lookups (favoring BM25), paraphrased or morphological queries (favoring dense projections), and multi-facet cross-concept queries where Reciprocal Rank Fusion beats both standalone retrievers. Reporting Recall@3, MRR@5, Citation Faithfulness, and p50/p95 query latency prevents misleading all-100% vanity dashboards.""",
    },
    {
        "id": "DOC-MLOPS-03",
        "title": "On-Device Quantized Inference & Streaming Telemetry Monitoring",
        "category": "ML & Edge Systems",
        "content": """# Edge Inference & Streaming MLOps Runbook

## 1. Post-Training INT8 Quantization for Mobile IMU Classifiers
When deploying 50 Hz accelerometer neural networks (BCSA-Net / CNN-BiLSTM) to Android via TensorFlow Lite, INT8 full-integer quantization reduces model footprint by roughly 3.6x and keeps single-window CPU inference under 8 ms without draining battery. Live sensor streams must undergo identical Butterworth low-pass filtering, gravity alignment, and feature scaling parity as offline training data; otherwise silent covariate shift corrupts activity predictions.

## 2. Detecting Data Drift with PSI and KS-Test
Production ML pipelines monitor feature distributions between the training baseline window and the active inference window using Population Stability Index (PSI) across 10 quantile bins plus the two-sample Kolmogorov-Smirnov (KS) test. A PSI below 0.10 indicates stable distribution; PSI between 0.10 and 0.25 signals moderate drift requiring operator watch; PSI above 0.25 raises ERR_COVARIATE_SHIFT_HIGH and triggers automated retraining alerts and shadow model evaluation before promoting v2 weights.

## 3. Graceful Rollback via Immutable Model Registry
Every trained model artifact stores semantic version, training timestamp, holdout F1 score, contamination threshold, and SHA-256 digest. If production anomaly false-positive rates exceed SLA thresholds after rollout, operators can revert the active rollback_pointer to the prior validated version in one atomic registry update.

## 4. Real-Time Risk Scoring & Contamination Thresholds
Streaming anomaly detectors evaluate incoming telemetry vectors across latency_ms, tx_velocity, error_rate, and cpu_pct using Z-score attribution and Isolation Forest scoring. Events exceeding the 0.50 risk threshold trigger immediate triage, with default contamination calibrated at 0.05 on clean baseline windows.""",
    },
    {
        "id": "DOC-RATE-04",
        "title": "API Rate Limiting, Backpressure & Zero-Downtime Deployment",
        "category": "Backend & Cloud",
        "content": """# Backend Traffic Control & Cloud Operations

## 1. Sliding-Window Log vs Token Bucket Rate Limiting
Token bucket limiters permit short burst traffic up to bucket capacity while enforcing a steady refill rate (for example 100 requests per minute per tenant API key), keeping memory footprint O(1) per key. Sliding-window log limiters avoid boundary-burst double-counting at minute edges by tracking exact request timestamps in sorted sets, raising ERR_QUOTA_BURST_EXCEEDED and returning HTTP 429 Too Many Requests with an accurate Retry-After header.

## 2. Dead-Letter Queues & Backpressure Handling
Background task workers consuming webhook or PDF ingestion queues separate transient network timeouts from poison-pill malformed payloads. Failed jobs retry with jittered exponential backoff up to three times before moving to a dead-letter queue (DLQ) tagged ERR_POISON_PAYLOAD with full stack trace and payload checksum so queue throughput never stalls.

## 3. Readiness vs Liveness Probes in Container Orchestration
Liveness probes (/health) verify only that the web worker event loop responds, preventing crash loops during temporary downstream outages. Readiness probes (/readyz) verify external database and model dependencies separately so load balancers drain traffic cleanly without killing healthy containers during cold database handshakes.

## 4. Adaptive Circuit Breakers & Pod Drain Windows
Upstream HTTP clients open circuit breakers when 5xx error ratios exceed 15% over a 30-second window, entering a half-open probe state after cooldown. During rolling deployments, pods honor a 25-second SIGTERM preStop drain window so in-flight requests finish cleanly without dropped connections.""",
    },
    {
        "id": "DOC-SEC-05",
        "title": "Procurement Compliance Audit & Security Governance Standard",
        "category": "Governance & Security",
        "content": """# Evidence-First Compliance & Security Governance

## 1. Separating Documentary Evidence from Registry Proof
Under Clause 5.1, audit pipelines distinguish DOCUMENT_ONLY quotes extracted from vendor PDFs against VERIFIED external registry responses (MCA21 CIN, Udyam MSME, BIS licence scope, GSTIN). A model mismatch—such as a vendor offering pump model P100X while attaching a BIS certificate covering only P100—creates a CONFLICT state requiring explicit human officer resolution rather than automated approval.

## 2. Constant-Time Session Signing & Path Traversal Guards
Session cookies and webhook secrets are verified using HMAC-SHA256 digests without storing plaintext secrets in repository configs or logs. Archive ingestion routines unpacking ZIP uploads must normalize every member path and assert containment inside the sandbox directory, blocking ERR_ZIPSLIP_TRAVERSAL attempts outside extraction roots.

## 3. Immutable Audit Ledger & Signing Key Rotation
Every compliance decision writes an append-only hash-chained ledger entry referencing the previous record digest. Signing secrets rotate every 90 days using versioned key identifiers (kid headers) with a dual-key validation grace period so active sessions remain verifiable during rotation.

## 4. PII Redaction & Retention Governance
Before assembling LLM synthesis prompts, redaction filters mask PAN, Aadhaar, and raw bank account digits while retaining the final four reference characters for reconciliation. Hot audit records remain online for 180 days prior to encrypted archival purge verification.""",
    },
]

EVAL_BENCHMARK_SET = [
    {
        "id": "Q-01",
        "category": "core",
        "query": "How do you prevent duplicate payment orders when a client retries a checkout request?",
        "expected_doc_id": "DOC-ARCH-01",
        "expected_keywords": ["idempotency-key", "sha-256", "uuidv4", "422"],
    },
    {
        "id": "Q-02",
        "category": "core",
        "query": "When should a Razorpay UPI callback mark a booking as captured?",
        "expected_doc_id": "DOC-ARCH-01",
        "expected_keywords": ["hmac-sha256", "x-razorpay-signature", "captured", "compare_digest"],
    },
    {
        "id": "Q-03",
        "category": "core",
        "query": "Why does fixed sliding-window chunking hurt structured technical documents?",
        "expected_doc_id": "DOC-RAG-02",
        "expected_keywords": ["slice", "heading-aware", "tables", "metadata"],
    },
    {
        "id": "Q-04",
        "category": "core",
        "query": "What smoothing formula combines sparse BM25 and dense cosine rankings without calibration?",
        "expected_doc_id": "DOC-RAG-02",
        "expected_keywords": ["reciprocal rank fusion", "k=60", "bm25", "rank"],
    },
    {
        "id": "Q-05",
        "category": "core",
        "query": "What latency and compression benefits does INT8 quantization provide for Android 50 Hz IMU models?",
        "expected_doc_id": "DOC-MLOPS-03",
        "expected_keywords": ["3.6x", "8 ms", "tflite", "butterworth"],
    },
    {
        "id": "Q-06",
        "category": "core",
        "query": "Which PSI thresholds indicate stable features versus critical covariate drift requiring retraining?",
        "expected_doc_id": "DOC-MLOPS-03",
        "expected_keywords": ["0.10", "0.25", "kolmogorov-smirnov", "retraining"],
    },
    {
        "id": "Q-07",
        "category": "core",
        "query": "How does a sliding-window log rate limiter prevent boundary bursts compared to token buckets?",
        "expected_doc_id": "DOC-RATE-04",
        "expected_keywords": ["429", "retry-after", "timestamps", "burst"],
    },
    {
        "id": "Q-08",
        "category": "core",
        "query": "Why should liveness probes not fail when a downstream database handshake is slow?",
        "expected_doc_id": "DOC-RATE-04",
        "expected_keywords": ["liveness", "readiness", "crash loops", "/health"],
    },
    {
        "id": "Q-09",
        "category": "core",
        "query": "What happens when an offered equipment model P100X differs from the BIS licence model P100?",
        "expected_doc_id": "DOC-SEC-05",
        "expected_keywords": ["p100x", "conflict", "document_only", "officer"],
    },
    {
        "id": "Q-10",
        "category": "core",
        "query": "How are ZIP uploads protected against ZipSlip directory traversal attacks?",
        "expected_doc_id": "DOC-SEC-05",
        "expected_keywords": ["zipslip", "normalize", "containment", "traversal"],
    },
    {
        "id": "Q-11",
        "category": "exact_lookup",
        "query": "What causes ERR_LEDGER_DRIFT_DETECTED at 23:30?",
        "expected_doc_id": "DOC-ARCH-01",
        "expected_keywords": ["err_ledger_drift_detected", "23:30", "paisa"],
    },
    {
        "id": "Q-12",
        "category": "exact_lookup",
        "query": "What does Clause 3.2 require for REFUND_FAILED_DLQ?",
        "expected_doc_id": "DOC-ARCH-01",
        "expected_keywords": ["refund_failed_dlq", "clause 3.2", "advisory"],
    },
    {
        "id": "Q-13",
        "category": "exact_lookup",
        "query": "When do background jobs emit ERR_POISON_PAYLOAD?",
        "expected_doc_id": "DOC-RATE-04",
        "expected_keywords": ["err_poison_payload", "checksum", "dlq"],
    },
    {
        "id": "Q-14",
        "category": "exact_lookup",
        "query": "What triggers ERR_QUOTA_BURST_EXCEEDED during minute edge bursts?",
        "expected_doc_id": "DOC-RATE-04",
        "expected_keywords": ["err_quota_burst_exceeded", "retry-after", "429"],
    },
    {
        "id": "Q-15",
        "category": "semantic_paraphrase",
        "query": "Deduplicating repeated payment submissions using hashed payload identifiers",
        "expected_doc_id": "DOC-ARCH-01",
        "expected_keywords": ["idempotency-key", "duplicate", "sha-256"],
    },
    {
        "id": "Q-16",
        "category": "semantic_paraphrase",
        "query": "Redacting masked banking digits before prompting language models",
        "expected_doc_id": "DOC-SEC-05",
        "expected_keywords": ["redaction", "pan", "aadhaar"],
    },
    {
        "id": "Q-17",
        "category": "semantic_paraphrase",
        "query": "Canonicalizing uploaded directories to prevent escaping sandboxed folders",
        "expected_doc_id": "DOC-SEC-05",
        "expected_keywords": ["normalize", "sandbox", "containment"],
    },
    {
        "id": "Q-18",
        "category": "cross_concept",
        "query": "Handling 5xx outages with 30-second breaker cooldowns and pod draining",
        "expected_doc_id": "DOC-RATE-04",
        "expected_keywords": ["25-second", "sigterm", "circuit"],
    },
    {
        "id": "Q-19",
        "category": "cross_concept",
        "query": "Rotating kid-versioned HMAC secrets on append-only compliance ledgers",
        "expected_doc_id": "DOC-SEC-05",
        "expected_keywords": ["90 days", "kid", "dual-key"],
    },
    {
        "id": "Q-20",
        "category": "cross_concept",
        "query": "Evaluating streaming Z-scores with 0.50 alerts and 0.05 contamination",
        "expected_doc_id": "DOC-MLOPS-03",
        "expected_keywords": ["0.50", "0.05", "z-score"],
    },
]
