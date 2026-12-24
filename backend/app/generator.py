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

_NUM_RE = re.compile(r"(?<![\d.])\d+(?:\.\d+)*(?![\d])")
_CITE_RE = re.compile(r"\[([A-Za-z0-9_:\-./]+)\]")


def _split_sentences(answer: str) -> list[str]:
    """Split answer into declarative sentences while keeping trailing [CHUNK_ID] citations attached."""
    normalized = re.sub(r"([.!?])\s*((?:\[[A-Za-z0-9_:\-./]+\]\s*)+)", r" \2\1 ", answer.strip())
    raw_parts = re.split(r"(?<=[.!?])\s+", normalized.strip())
    sentences: list[str] = []
    for part in raw_parts:
        s = part.strip()
        clean = re.sub(r"\[[^\]]+\]", "", s).strip()
        if len(clean) > 12 and tokenize(clean):
            sentences.append(s)
    return sentences


def _format_cited_sentence(sentence: str, chunk_id: str) -> str:
    s = sentence.strip()
    if s and s[-1] in ".!?":
        return f"{s[:-1]} [{chunk_id}]{s[-1]}"
    return f"{s} [{chunk_id}]."


def compute_faithfulness(answer: str, retrieved_chunks: list[dict[str, Any]]) -> dict[str, Any]:
    """Verify every declarative sentence in the answer against retrieved chunk evidence."""
    sentences = _split_sentences(answer)
    if not sentences or not retrieved_chunks:
        return {"score": 0.0, "supported_sentences": 0, "total_sentences": len(sentences), "details": []}

    chunk_map = {c["id"]: c for c in retrieved_chunks}
    chunk_token_sets = [set(tokenize(c["text"])) for c in retrieved_chunks]
    chunk_num_sets = [set(_NUM_RE.findall(c["text"].lower())) for c in retrieved_chunks]
    supported = 0
    details = []

    for sent in sentences:
        cited_ids = _CITE_RE.findall(sent)
        clean_sent = re.sub(r"\[[^\]]+\]", "", sent)
        s_toks = set(tokenize(clean_sent))
        nums = set(_NUM_RE.findall(clean_sent.lower()))
        best_overlap = 0.0
        best_chunk_id = retrieved_chunks[0]["id"]
        num_matched = True

        for chunk, c_toks, c_nums in zip(retrieved_chunks, chunk_token_sets, chunk_num_sets):
            if not s_toks:
                continue
            ov = len(s_toks & c_toks) / max(1, len(s_toks))
            if ov > best_overlap:
                best_overlap = ov
                best_chunk_id = chunk["id"]
                num_matched = nums.issubset(c_nums) if nums else True

        valid_citations = all(cid in chunk_map for cid in cited_ids) if cited_ids else True
        ok = best_overlap >= 0.45 and num_matched and valid_citations
        if ok:
            supported += 1
        details.append(
            {
                "sentence": sent,
                "supported": ok,
                "overlap": round(best_overlap, 3),
                "best_chunk_id": best_chunk_id,
                "numeric_verified": num_matched,
                "citations_valid": valid_citations,
            }
        )

    score = round(supported / len(sentences), 3)
    return {
        "score": score,
        "supported_sentences": supported,
        "total_sentences": len(sentences),
        "details": details,
    }


def _extract_chunk_sentences(text: str) -> list[str]:
    """Extract clean prose sentences from a chunk, skipping Markdown heading lines."""
    lines = [re.sub(r"^#{1,4}\s+[^\n]*$", "", ln).strip() for ln in text.splitlines()]
    body = " ".join(ln for ln in lines if ln)
    return [s.strip() for s in re.split(r"(?<=[.!?])\s+", body) if len(s.strip()) > 20]


def local_extractive_synthesize(query: str, chunks: list[dict[str, Any]]) -> str:
    """Synthesize a crisp, cited answer strictly from top retrieved evidence spans."""
    if not chunks:
        return "No relevant context chunks were retrieved from the indexed corpus."
    q_toks = set(tokenize(query))

    candidates: list[tuple[int, int, int, str, str]] = []
    for chunk_idx, c in enumerate(chunks[:3]):
        for s in _extract_chunk_sentences(c["text"]):
            ov = len(set(tokenize(s)) & q_toks)
            candidates.append((ov, -chunk_idx, len(s), s, c["id"]))

    candidates.sort(key=lambda item: (item[0], item[1], item[2]), reverse=True)
    relevant = [item for item in candidates if item[0] > 0]
    pool = relevant if relevant else candidates

    picked_lines: list[str] = []
    used_sents: set[str] = set()
    for _, _, _, s, cid in pool:
        norm = s.lower()
        if norm in used_sents:
            continue
        used_sents.add(norm)
        picked_lines.append(_format_cited_sentence(s, cid))
        if len(picked_lines) >= 3:
            break

    if not picked_lines:
        top = chunks[0]
        snippet = top["text"][:240].strip()
        return _format_cited_sentence(snippet, top["id"])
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
