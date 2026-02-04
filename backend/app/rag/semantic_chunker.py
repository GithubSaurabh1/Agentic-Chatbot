"""
Semantic Chunking – Production-grade document splitting.

Key guarantees:
- Preserves semantic coherence
- Avoids embedding explosion
- Stable behavior across PDFs, research papers, manuals
- Safe fallbacks (never returns zero chunks unless document is empty)

Designed for:
- nomic-embed-text-v1.5 (768d)
- RAG pipelines with pgvector
"""

from __future__ import annotations

import re
from typing import List
import numpy as np

from app.rag.embeddings import get_embeddings_batch
import sys
import os

# Add backend directory to sys.path to allow running this file directly
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))
from app.config import settings


# ────────────────────────────────────────────────────────────────
# SENTENCE SPLITTING (ROBUST)
# ────────────────────────────────────────────────────────────────

_SENTENCE_BOUNDARY_REGEX = re.compile(
    r"""
    (?<!\w\.\w.)           # ignore abbreviations like U.S.
    (?<![A-Z][a-z]\.)      # ignore Mr., Dr.
    (?<=\.|\?|!)\s+        # sentence end
    """,
    re.VERBOSE,
)


def split_into_sentences(text: str) -> List[str]:
    """
    Split text into sentences while preserving headings and bullet lines.
    """
    if not text:
        return []

    # Normalize whitespace
    text = re.sub(r"\n{2,}", "\n\n", text)
    text = re.sub(r"[ \t]+", " ", text)

    # Split paragraphs first (important for PDFs)
    paragraphs = [p.strip() for p in text.split("\n\n") if p.strip()]

    sentences: List[str] = []

    for para in paragraphs:
        # Headings or very short lines → keep as atomic sentence
        if len(para) < 80 or para.isupper():
            sentences.append(para)
            continue

        parts = re.split(_SENTENCE_BOUNDARY_REGEX, para)
        sentences.extend(p.strip() for p in parts if p.strip())

    return sentences


# ────────────────────────────────────────────────────────────────
# SEMANTIC SIMILARITY
# ────────────────────────────────────────────────────────────────

def _cosine_sim(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.dot(a, b))


def calculate_similarities(sentences: List[str]) -> np.ndarray:
    """
    Compute cosine similarity between consecutive sentence embeddings.
    """
    if len(sentences) < 2:
        return np.array([])

    # Generate embeddings for all sentences
    embeddings = get_embeddings_batch(sentences)

    # Calculate cosine similarities between consecutive sentences
    sims = np.empty(len(embeddings) - 1, dtype=np.float32)
    for i in range(len(sims)):
        sims[i] = _cosine_sim(embeddings[i], embeddings[i + 1])

    return sims


# ────────────────────────────────────────────────────────────────
# SEMANTIC CHUNKING CORE
# ────────────────────────────────────────────────────────────────

def semantic_chunk(
    text: str,
    target_chunk_size: int | None = None,
    overlap_sentences: int = 2,
    similarity_threshold: float | None = None,
) -> List[str]:
    """
    Create semantically coherent chunks with safety fallbacks.
    """
    target_chunk_size = target_chunk_size or settings.CHUNK_SIZE
    similarity_threshold = similarity_threshold or settings.SEMANTIC_THRESHOLD

    sentences = split_into_sentences(text)

    if not sentences:
        return []

    if len(sentences) == 1:
        return sentences

    # Hard cap to prevent pathological PDFs
    MAX_SENTENCES = 1500
    if len(sentences) > MAX_SENTENCES:
        sentences = sentences[:MAX_SENTENCES]

    similarities = calculate_similarities(sentences)

    # ── Step 1: Sentence grouping ────────────────────────────────
    groups: List[List[str]] = []
    current = [sentences[0]]

    for i, sim in enumerate(similarities):
        if sim >= similarity_threshold:
            current.append(sentences[i + 1])
        else:
            groups.append(current)
            current = [sentences[i + 1]]

    if current:
        groups.append(current)

    # ── Step 2: Chunk assembly ──────────────────────────────────
    chunks: List[str] = []
    buf: List[str] = []
    buf_len = 0

    for group in groups:
        group_text = " ".join(group)
        group_len = len(group_text)

        if buf_len + group_len > target_chunk_size and buf:
            chunks.append(" ".join(buf))

            # Overlap
            buf = buf[-overlap_sentences:] if overlap_sentences else []
            buf_len = len(" ".join(buf))

        buf.extend(group)
        buf_len += group_len + 1

    if buf:
        chunks.append(" ".join(buf))

    # ── Step 3: Safety cleanup ──────────────────────────────────
    MAX_CHUNK_SIZE = target_chunk_size * 1.5

    final_chunks: List[str] = []
    for chunk in chunks:
        if len(chunk) <= MAX_CHUNK_SIZE:
            final_chunks.append(chunk)
        else:
            # fallback split (never lose content)
            for i in range(0, len(chunk), target_chunk_size):
                final_chunks.append(chunk[i : i + target_chunk_size])

    return final_chunks


# ────────────────────────────────────────────────────────────────
# TESTING
# ────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    print("=" * 70)
    print("SEMANTIC CHUNKER – PRODUCTION TEST")
    print("=" * 70)

    sample = """
Artificial Intelligence Overview

Artificial intelligence (AI) is intelligence demonstrated by machines.
Machine learning is a subset of AI. Deep learning uses neural networks.

Natural Language Processing

NLP enables computers to understand human language.
Chatbots and translation systems rely heavily on NLP.

Computer Vision

Computer vision enables machines to interpret images and video.
Object detection and face recognition are common tasks.
    """.strip()

    chunks = semantic_chunk(sample)

    print(f"Chunks produced: {len(chunks)}\n")
    for i, c in enumerate(chunks, 1):
        print(f"--- Chunk {i} ({len(c)} chars) ---")
        print(c)
        print()
