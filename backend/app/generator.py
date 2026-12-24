from __future__ import annotations
import os
import re
from typing import Any

from .retriever import tokenize

GEMINI_AVAILABLE = False
try:
    from google import genai
    GEMINI_AVAILABLE = True
except Exception:
    genai = None


def compute_faithfulness(answer: str, retrieved_chunks: list[dict[str, Any]]) -> dict[str, Any]:
    """Verify every declarative sentence in the answer against retrieved chunk evidence."""
    sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", answer.strip()) if len(s.strip()) > 12]
    if not sentences or not retrieved_chunks:
        return {"score": 0.0, "supported_sentences": 0, "total_sentences": len(sentences), "details": []}

    chunk_token_sets = [set(tokenize(c["text"])) for c in retrieved_chunks]
    chunk_texts_low = [c["text"].lower() for c in retrieved_chunks]
    supported = 0
    details = []

    for sent in sentences:
        clean_sent = re.sub(r"\[[^\]]+\]", "", sent)
        s_toks = set(tokenize(clean_sent))
        nums = set(re.findall(r"\b\d+(?:\.\d+)?\b", clean_sent))
        best_overlap = 0.0
        best_chunk_id = retrieved_chunks[0]["id"]
        num_matched = True

        for chunk, c_toks, c_low in zip(retrieved_chunks, chunk_token_sets, chunk_texts_low):
            if not s_toks:
                continue
            ov = len(s_toks & c_toks) / max(1, len(s_toks))
            if ov > best_overlap:
                best_overlap = ov
                best_chunk_id = chunk["id"]
                num_matched = all(n in c_low for n in nums) if nums else True

        ok = best_overlap >= 0.45 and num_matched
        if ok:
            supported += 1
        details.append(
            {
                "sentence": sent,
                "supported": ok,
                "overlap": round(best_overlap, 3),
                "best_chunk_id": best_chunk_id,
            }
        )

    score = round(supported / len(sentences), 3)
    return {
        "score": score,
        "supported_sentences": supported,
        "total_sentences": len(sentences),
        "details": details,
    }


def local_extractive_synthesize(query: str, chunks: list[dict[str, Any]]) -> str:
    """Synthesize a crisp, cited answer strictly from top retrieved evidence spans."""
    if not chunks:
        return "No relevant context chunks were retrieved from the indexed corpus."
    q_toks = set(tokenize(query))
    picked_lines: list[str] = []
    used_sents: set[str] = set()

    for c in chunks[:3]:
        sents = [s.strip() for s in re.split(r"(?<=[.!?])\s+", c["text"].replace("\n", " ")) if len(s.strip()) > 20]
        scored = sorted(
            sents,
            key=lambda s: (len(set(tokenize(s)) & q_toks), len(s)),
            reverse=True,
        )
        for s in scored[:2]:
            norm = s.lower()
            if norm not in used_sents:
                used_sents.add(norm)
                picked_lines.append(f"{s} [{c['id']}]")
                if len(picked_lines) >= 4:
                    break
        if len(picked_lines) >= 4:
            break

    if not picked_lines:
        top = chunks[0]
        return f"{top['text'][:240].strip()} [{top['id']}]"
    return " ".join(picked_lines)


class AnswerSynthesizer:
    def __init__(self):
        self.key = os.getenv("GEMINI_API_KEY", "").strip()
        self.model = os.getenv("GEMINI_MODEL", "gemini-2.5-flash").strip() or "gemini-2.5-flash"
        try:
            self.client = genai.Client(api_key=self.key) if self.key and GEMINI_AVAILABLE else None
        except Exception:
            self.client = None

    @property
    def enabled(self) -> bool:
        return self.client is not None

    def generate(self, query: str, chunks: list[dict[str, Any]]) -> dict[str, Any]:
        if self.client and chunks:
            context_block = "\n\n".join(
                f"[{c['id']} | {c['doc_title']} | {c['section']}]\n{c['text']}" for c in chunks[:4]
            )
            prompt = (
                "Answer the technical question using ONLY the context chunks below. "
                "Cite chunk IDs in square brackets (e.g. [DOC-ARCH-01::S-001]) on every factual sentence. "
                "Do not invent metrics or outside claims.\n\n"
                f"QUESTION: {query}\n\nCONTEXT:\n{context_block}"
            )
            try:
                resp = self.client.models.generate_content(model=self.model, contents=prompt)
                text = (getattr(resp, "text", "") or "").strip()
                if text:
                    faith = compute_faithfulness(text, chunks)
                    return {"answer": text, "mode": "GEMINI", "faithfulness": faith}
            except Exception:
                pass

        answer = local_extractive_synthesize(query, chunks)
        faith = compute_faithfulness(answer, chunks)
        return {"answer": answer, "mode": "LOCAL_EXTRACTIVE", "faithfulness": faith}
