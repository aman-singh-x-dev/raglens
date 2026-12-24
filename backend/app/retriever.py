from __future__ import annotations
import math
import re
import time
from collections import Counter
from typing import Any

import numpy as np
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "for", "from", "how",
    "in", "is", "it", "of", "on", "or", "that", "the", "to", "what", "when",
    "where", "which", "why", "with", "do", "does", "you", "your",
}


def tokenize(text: str) -> list[str]:
    tokens = re.findall(r"[a-z0-9][a-z0-9\-/\.]*", text.lower())
    return [t for t in tokens if t not in STOPWORDS and len(t) > 1]


class HybridRetriever:
    """In-memory hybrid search combining Okapi BM25, SVD dense cosine, and RRF."""

    def __init__(self, chunks: list[dict[str, Any]]):
        self.chunks = chunks
        self.n = len(chunks)
        self._build_bm25()
        self._build_dense()

    def _build_bm25(self) -> None:
        self.tokenized = [tokenize(f"{c['doc_title']} {c['section']} {c['text']}") for c in self.chunks]
        self.doc_lens = [len(t) for t in self.tokenized]
        self.avg_dl = (sum(self.doc_lens) / self.n) if self.n else 1.0
        self.tfs = [Counter(t) for t in self.tokenized]
        df: Counter[str] = Counter()
        for toks in self.tokenized:
            for term in set(toks):
                df[term] += 1
        self.idf = {
            term: math.log(((self.n - freq + 0.5) / (freq + 0.5)) + 1.0)
            for term, freq in df.items()
        }

    def _bm25_scores(self, query: str, k1: float = 1.5, b: float = 0.75) -> list[float]:
        q_terms = tokenize(query)
        if not q_terms or not self.n:
            return [0.0] * self.n
        scores = [0.0] * self.n
        for idx, tf_map in enumerate(self.tfs):
            dl = self.doc_lens[idx]
            norm = 1.0 - b + b * (dl / self.avg_dl)
            s = 0.0
            for term in q_terms:
                if term not in tf_map:
                    continue
                tf = tf_map[term]
                idf = self.idf.get(term, 0.0)
                s += idf * ((tf * (k1 + 1.0)) / (tf + k1 * norm))
            scores[idx] = s
        return scores

    def _build_dense(self) -> None:
        if not self.chunks:
            self.vectorizer = None
            self.svd = None
            self.dense_matrix = np.zeros((0, 1))
            return
        corpus = [f"{c['doc_title']} | {c['section']} | {c['text']}" for c in self.chunks]
        self.vectorizer = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, min_df=1)
        tfidf = self.vectorizer.fit_transform(corpus)
        n_features = tfidf.shape[1]
        if self.n >= 6 and n_features >= 8:
            dims = min(48, self.n - 1, n_features - 1)
            self.svd = TruncatedSVD(n_components=dims, random_state=42)
            projected = self.svd.fit_transform(tfidf)
            norms = np.linalg.norm(projected, axis=1, keepdims=True) + 1e-12
            self.dense_matrix = projected / norms
        else:
            self.svd = None
            self.dense_matrix = tfidf

    def _dense_scores(self, query: str) -> list[float]:
        if not self.chunks or self.vectorizer is None:
            return []
        q_tfidf = self.vectorizer.transform([query])
        if self.svd is not None:
            q_proj = self.svd.transform(q_tfidf)
            q_vec = q_proj / (np.linalg.norm(q_proj, axis=1, keepdims=True) + 1e-12)
            sims = cosine_similarity(q_vec, self.dense_matrix)[0]
        else:
            sims = cosine_similarity(q_tfidf, self.dense_matrix)[0]
        return [float(max(0.0, x)) for x in sims]

    def search(self, query: str, mode: str = "hybrid_rrf", top_k: int = 5, rrf_k: int = 60) -> tuple[list[dict[str, Any]], float]:
        t0 = time.perf_counter()
        if not self.chunks:
            return [], 0.0

        bm25 = self._bm25_scores(query)
        dense = self._dense_scores(query)

        bm25_order = sorted(range(self.n), key=lambda i: (-bm25[i], i))
        dense_order = sorted(range(self.n), key=lambda i: (-dense[i], i))
        bm25_rank = {idx: rank + 1 for rank, idx in enumerate(bm25_order)}
        dense_rank = {idx: rank + 1 for rank, idx in enumerate(dense_order)}

        scored_indices = list(range(self.n))
        rrf_scores = [0.0] * self.n
        for idx in scored_indices:
            b_comp = (1.0 / (rrf_k + bm25_rank[idx])) if bm25[idx] > 0 else (0.15 / (rrf_k + bm25_rank[idx]))
            d_comp = (1.0 / (rrf_k + dense_rank[idx])) if dense[idx] > 0 else (0.15 / (rrf_k + dense_rank[idx]))
            rrf_scores[idx] = b_comp + d_comp

        if mode == "bm25":
            ranked = bm25_order[:top_k]
        elif mode == "dense":
            ranked = dense_order[:top_k]
        else:
            ranked = sorted(scored_indices, key=lambda i: (-rrf_scores[i], i))[:top_k]

        results: list[dict[str, Any]] = []
        for rank_pos, idx in enumerate(ranked, start=1):
            c = self.chunks[idx]
            final_score = bm25[idx] if mode == "bm25" else dense[idx] if mode == "dense" else rrf_scores[idx]
            results.append(
                {
                    **c,
                    "rank": rank_pos,
                    "score": round(float(final_score), 5),
                    "bm25_score": round(float(bm25[idx]), 4),
                    "bm25_rank": bm25_rank[idx],
                    "dense_score": round(float(dense[idx]), 4),
                    "dense_rank": dense_rank[idx],
                    "rrf_score": round(float(rrf_scores[idx]), 5),
                }
            )

        elapsed_ms = round((time.perf_counter() - t0) * 1000, 3)
        return results, elapsed_ms
