from __future__ import annotations
import re
from typing import Any


def extract_text_from_upload(filename: str, raw: bytes) -> str:
    low = filename.lower()
    if low.endswith(".pdf"):
        import pymupdf

        doc = pymupdf.open(stream=raw, filetype="pdf")
        pages = []
        for idx, page in enumerate(doc, start=1):
            text = page.get_text("text").strip()
            if text:
                pages.append(f"## Page {idx}\n{text}")
        return "\n\n".join(pages)
    return raw.decode("utf-8", errors="ignore")


def chunk_fixed(doc_id: str, doc_title: str, content: str, max_words: int = 95, overlap: int = 20) -> list[dict[str, Any]]:
    """Split text into overlapping fixed-size word windows with safe step bounds."""
    if max_words < 1:
        raise ValueError("max_words must be at least 1")
    safe_overlap = max(0, min(overlap, max_words - 1))
    words = content.split()
    if not words:
        return []
    step = max(1, max_words - safe_overlap)
    chunks: list[dict[str, Any]] = []
    idx = 0
    pos = 0
    while pos < len(words):
        slice_words = words[pos : pos + max_words]
        text = " ".join(slice_words).strip()
        if text:
            idx += 1
            chunks.append(
                {
                    "id": f"{doc_id}::F-{idx:03d}",
                    "doc_id": doc_id,
                    "doc_title": doc_title,
                    "section": f"Fixed Window #{idx}",
                    "strategy": "fixed",
                    "word_count": len(slice_words),
                    "text": text,
                }
            )
        if pos + max_words >= len(words):
            break
        pos += step
    return chunks


def chunk_semantic(doc_id: str, doc_title: str, content: str, target_words: int = 135) -> list[dict[str, Any]]:
    """Split on Markdown headings and paragraph boundaries while keeping section context intact."""
    lines = content.splitlines()
    blocks: list[tuple[str, str]] = []
    current_heading = doc_title
    para_buf: list[str] = []

    def _flush_para():
        nonlocal para_buf
        txt = " ".join(" ".join(para_buf).split()).strip()
        if txt:
            blocks.append((current_heading, txt))
        para_buf = []

    for line in lines:
        stripped = line.strip()
        if re.match(r"^#{1,4}\s+", stripped):
            _flush_para()
            current_heading = re.sub(r"^#{1,4}\s+", "", stripped).strip()
        elif not stripped:
            _flush_para()
        else:
            para_buf.append(stripped)
    _flush_para()

    chunks: list[dict[str, Any]] = []
    idx = 0
    buf_section = doc_title
    buf_parts: list[str] = []
    buf_words = 0

    def _flush_chunk():
        nonlocal idx, buf_parts, buf_words
        if not buf_parts:
            return
        idx += 1
        combined = "\n\n".join(buf_parts).strip()
        chunks.append(
            {
                "id": f"{doc_id}::S-{idx:03d}",
                "doc_id": doc_id,
                "doc_title": doc_title,
                "section": buf_section,
                "strategy": "semantic",
                "word_count": len(combined.split()),
                "text": combined,
            }
        )
        buf_parts = []
        buf_words = 0

    for sec, text in blocks:
        w = len(text.split())
        if buf_parts and (sec != buf_section or buf_words + w > target_words):
            _flush_chunk()
        if not buf_parts:
            buf_section = sec
        buf_parts.append(text)
        buf_words += w

    _flush_chunk()
    return chunks


def build_chunks(documents: list[dict[str, Any]], strategy: str = "semantic") -> list[dict[str, Any]]:
    fn = chunk_semantic if strategy == "semantic" else chunk_fixed
    out: list[dict[str, Any]] = []
    for d in documents:
        out.extend(fn(d["id"], d["title"], d["content"]))
    return out
