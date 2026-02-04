"""
Thread-scoped semantic document retrieval using PostgreSQL + pgvector.

Rules:
- Only retrieve documents for ONE thread
- No hallucination fallback
- Deterministic, explainable results
"""

from typing import List, Tuple, Optional
import logging
from app.database import get_db
from app.rag.embeddings import get_embedding
from app.config import settings

logger = logging.getLogger(__name__)


# ───────────────────────────────────────────────
# CROSS-ENCODER (LAZY LOADED)
# ───────────────────────────────────────────────

_cross_encoder = None

def get_cross_encoder():
    """
    Lazy-load cross-encoder model to avoid overhead when not used.
    ~80MB download on first use.
    """
    global _cross_encoder
    if _cross_encoder is None:
        from sentence_transformers import CrossEncoder
        logger.info(f"[CROSS-ENCODER] Loading model: {settings.CROSS_ENCODER_MODEL}")
        _cross_encoder = CrossEncoder(settings.CROSS_ENCODER_MODEL)
        logger.info("[CROSS-ENCODER] ✓ Model loaded")
    return _cross_encoder


def rerank_with_cross_encoder(
    query: str,
    candidates: List[Tuple[str, str, float, dict]]
) -> List[Tuple[str, str, float, dict]]:
    """
    Re-rank candidates using cross-encoder for improved precision.
    
    Cross-encoders are more accurate than bi-encoders but slower,
    so we use them as a second-stage ranker on top candidates only.
    
    Args:
        query: The search query
        candidates: List of (text, doc_name, score, metadata) tuples
        
    Returns:
        Re-ranked candidates with updated scores
    """
    if not candidates:
        return candidates
    
    try:
        cross_encoder = get_cross_encoder()
        
        # Prepare pairs for cross-encoder
        pairs = [(query, text) for text, _, _, _ in candidates]
        
        # Get cross-encoder scores
        ce_scores = cross_encoder.predict(pairs)
        
        # Combine with original scores (weighted average)
        # Cross-encoder score has more weight as it's more accurate
        reranked = []
        for i, (text, doc, orig_score, metadata) in enumerate(candidates):
            # Normalize CE score (typically -10 to 10) to 0-1 range
            ce_score_normalized = (ce_scores[i] + 10) / 20
            ce_score_normalized = max(0, min(1, ce_score_normalized))
            
            # Weighted combination: 70% cross-encoder, 30% vector similarity
            combined_score = 0.7 * ce_score_normalized + 0.3 * orig_score
            reranked.append((text, doc, combined_score, metadata))
        
        # Sort by combined score
        reranked.sort(key=lambda x: x[2], reverse=True)
        
        logger.info(f"[CROSS-ENCODER] Re-ranked {len(candidates)} candidates")
        return reranked
        
    except Exception as e:
        logger.warning(f"[CROSS-ENCODER] Re-ranking failed: {e}, using original order")
        return candidates


# ───────────────────────────────────────────────
# BOILERPLATE FILTERING
# ───────────────────────────────────────────────

BOILERPLATE_PATTERNS = [
    "creative commons",
    "license",
    "copyright",
    "all rights reserved",
    "terms of use",
    "privacy policy",
    "table of contents",
    "chapter",
    "page number",
]

def is_boilerplate(text: str) -> bool:
    t = text.lower()
    return any(p in t for p in BOILERPLATE_PATTERNS)


# ───────────────────────────────────────────────
# CORE RETRIEVER
# ───────────────────────────────────────────────

def retrieve_documents(
    *,
    query: str,
    thread_id: str,
    top_k: int | None = None,
    min_similarity: float | None = None,
) -> List[Tuple[str, str, float]]:
    """
    ENHANCED: Adaptive top-k based on document size with input validation.
    
    Args:
        query: Search query string
        thread_id: Thread ID to scope the search
        top_k: Number of results (None = auto-adaptive)
        min_similarity: Override minimum similarity threshold (None = use settings)
    """
    
    # ─── INPUT VALIDATION ───────────────────────────────────────────
    # Reject empty or whitespace-only queries
    if not query or not query.strip():
        logger.warning("[RETRIEVER] Empty query - returning no results")
        return []
    
    # Reject queries that are too short to be meaningful
    if len(query.strip()) < 2:
        logger.warning("[RETRIEVER] Query too short - returning no results")
        return []
    
    # Use override or fall back to settings
    similarity_threshold = min_similarity if min_similarity is not None else settings.MIN_SIMILARITY_SCORE
    
    # Get total chunks for this thread
    with get_db() as conn:
        with conn.cursor() as cur:
            cur.execute(
                "SELECT COUNT(*) FROM document_chunks WHERE thread_id = %s",
                (thread_id,)
            )
            total_chunks = cur.fetchone()[0]
    
    if total_chunks == 0:
        return []
    
    # Adaptive top-k based on document size
    # Check for None OR 0 to trigger auto-adaptive mode
    if top_k is None or top_k == 0:
        if total_chunks < 10:
            top_k = 3  # Small doc: few chunks
        elif total_chunks < 50:
            top_k = 5  # Medium doc
        elif total_chunks < 100:
            top_k = 8  # Large doc
        else:
            top_k = 10  # Very large doc
        
        logger.info(f"[RETRIEVER] Auto top-k={top_k} for {total_chunks} chunks")
    
    # Use hierarchical retrieval for large documents
    if total_chunks > 20:
        return hierarchical_retrieve(query, thread_id, top_k, similarity_threshold)
    
    # Standard retrieval for smaller documents
    emb = get_embedding(query)
    emb_str = "[" + ",".join(map(str, emb)) + "]"

    with get_db() as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                SELECT
                    chunk_text,
                    document_name,
                    1 - (embedding <=> %s::vector) AS similarity
                FROM document_chunks
                WHERE thread_id = %s
                ORDER BY embedding <=> %s::vector
                LIMIT %s
                """,
                (emb_str, thread_id, emb_str, top_k * 2),
            )
            rows = cur.fetchall()

    if not rows:
        return []

    # Filter and return using the similarity threshold
    filtered = [
        (text, doc, score)
        for text, doc, score in rows
        if score >= similarity_threshold and not is_boilerplate(text)
    ]

    if not filtered and rows:
        filtered = rows[:top_k]

    filtered.sort(key=lambda x: x[2], reverse=True)
    return filtered[:top_k]



def hierarchical_retrieve(
    query: str,
    thread_id: str,
    top_k: int = 5,
    similarity_threshold: float | None = None,
) -> List[Tuple[str, str, float]]:
    """
    Two-stage retrieval for large documents with quality improvements:
    
    Stage 1: Broad search (get top 30 candidates)
    Stage 2: Quality filtering (min length, boilerplate)
    Stage 3: Re-rank with cross-encoder (if enabled) or heuristic scoring
    Stage 4: Threshold filtering with fallback
    
    Args:
        query: Search query string
        thread_id: Thread ID to scope the search
        top_k: Number of results to return
        similarity_threshold: Minimum similarity score (None = use settings.RELEVANCE_THRESHOLD)
    """
    
    from app.rag.embeddings import get_embedding
    from app.database import get_db
    from app.config import settings
    
    # Stage 1: Cast wide net (get more candidates for filtering)
    emb = get_embedding(query)
    emb_str = "[" + ",".join(map(str, emb)) + "]"
    
    with get_db() as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                SELECT
                    chunk_text,
                    document_name,
                    metadata,
                    1 - (embedding <=> %s::vector) AS similarity
                FROM document_chunks
                WHERE thread_id = %s
                ORDER BY embedding <=> %s::vector
                LIMIT 30
                """,
                (emb_str, thread_id, emb_str),
            )
            candidates = cur.fetchall()
    
    if not candidates:
        return []
    
    # Stage 2: Quality filtering
    # Filter out chunks that are too short or boilerplate-heavy
    quality_filtered = []
    filtered_count = 0
    
    for text, doc, metadata, base_score in candidates:
        chunk_len = len(text.strip())
        
        # Skip chunks that are too short to be meaningful
        if chunk_len < settings.MIN_CHUNK_LENGTH:
            filtered_count += 1
            continue
        
        # Skip boilerplate-heavy chunks (but keep if high similarity)
        if is_boilerplate(text) and base_score < 0.8:
            filtered_count += 1
            continue
        
        quality_filtered.append((text, doc, base_score, metadata))
    
    if filtered_count > 0:
        logger.info(f"[RETRIEVER] Filtered {filtered_count} low-quality chunks")
    
    if not quality_filtered:
        # Fallback: return original candidates if all were filtered
        logger.warning("[RETRIEVER] All chunks filtered, using fallback")
        quality_filtered = [(text, doc, score, meta) for text, doc, meta, score in candidates[:top_k]]
    
    # Stage 3: Re-ranking
    if settings.USE_CROSS_ENCODER and len(quality_filtered) > 0:
        # Use cross-encoder for more accurate ranking
        scored = rerank_with_cross_encoder(query, quality_filtered)
    else:
        # Heuristic scoring (faster, no model needed)
        scored = []
        for text, doc, base_score, metadata in quality_filtered:
            score = base_score
            
            # Boost for query terms present in text
            query_terms = set(query.lower().split())
            text_terms = set(text.lower().split())
            term_overlap = len(query_terms & text_terms) / len(query_terms) if query_terms else 0
            score += term_overlap * 0.1  # Small boost
            
            # Length normalization (prefer medium-length chunks)
            chunk_len = metadata.get('char_len', len(text))
            if 200 < chunk_len < 1000:
                score += 0.05  # Slight boost for good length
            
            scored.append((text, doc, score, metadata))
        
        # Sort by enhanced score
        scored.sort(key=lambda x: x[2], reverse=True)
    
    if scored:
        logger.info(f"[RETRIEVER] Top 3 candidates:")
        for t, d, s, _ in scored[:3]:
            logger.info(f"   ({s:.3f}) {t[:100].replace(chr(10), ' ')}...")

    # Stage 4: Threshold filtering with fallback
    # Use higher quality threshold (0.65) but with fallback
    min_score = similarity_threshold if similarity_threshold is not None else settings.RELEVANCE_THRESHOLD
    
    # Separate high-confidence and low-confidence results  
    high_confidence = []
    low_confidence = []
    
    for text, doc, score, metadata in scored:
        if score >= min_score:
            high_confidence.append((text, doc, score))
        else:
            low_confidence.append((text, doc, score))
    
    # Log confidence breakdown
    if high_confidence:
        logger.info(f"[RETRIEVER] {len(high_confidence)} high-confidence results (>= {min_score})")
    if low_confidence:
        logger.info(f"[RETRIEVER] {len(low_confidence)} low-confidence results (< {min_score})")
    
    # Prefer high-confidence, but include low-confidence if needed
    if len(high_confidence) >= top_k:
        return high_confidence[:top_k]
    else:
        # Include some low-confidence results to meet top_k
        combined = high_confidence + low_confidence
        if len(combined) < 3 and scored:
            # Ensure at least 3 results (fallback)
            combined = [(text, doc, score) for text, doc, score, _ in scored[:3]]
        return combined[:top_k]


# ───────────────────────────────────────────────
# CONTEXT FORMATTER
# ───────────────────────────────────────────────

def format_context_smart(
    docs: List[Tuple[str, str, float]],
    max_tokens: int = 6000
) -> str:
    """
    Format context with token limit awareness and confidence indicators.
    
    For large documents with many chunks, we need to:
    1. Fit within LLM context window
    2. Include most relevant chunks
    3. Show document structure
    4. Indicate confidence levels for grounding
    """
    
    if not docs:
        return ""
    
    # Rough token estimate (4 chars ≈ 1 token)
    def estimate_tokens(text: str) -> int:
        return len(text) // 4
    
    def get_confidence_badge(score: float) -> str:
        """Return confidence indicator based on similarity score."""
        if score >= 0.8:
            return "🟢 HIGH"
        elif score >= 0.65:
            return "🟡 MEDIUM"
        else:
            return "🔴 LOW"
    
    blocks = []
    total_tokens = 0
    
    for i, (text, doc, score) in enumerate(docs, 1):
        chunk_tokens = estimate_tokens(text)
        
        # Check if adding this chunk would exceed limit
        if total_tokens + chunk_tokens > max_tokens:
            # Add truncation notice
            remaining = len(docs) - i + 1
            blocks.append(f"\n... ({remaining} more relevant chunks truncated for brevity)")
            break
        
        # Add confidence badge
        confidence = get_confidence_badge(score)
        
        # Add chunk with confidence indicator
        block = f"""[Document: {doc} | Chunk {i} | Similarity: {score:.3f} | Confidence: {confidence}]
{text.strip()}"""
        
        blocks.append(block)
        total_tokens += chunk_tokens
    
    return "\n\n" + ("─" * 90 + "\n\n").join(blocks)


# ───────────────────────────────────────────────
# DIAGNOSTICS
# ───────────────────────────────────────────────

def count_chunks(thread_id: str) -> int:
    with get_db() as conn:
        with conn.cursor() as cur:
            cur.execute(
                "SELECT COUNT(*) FROM document_chunks WHERE thread_id = %s",
                (thread_id,),
            )
            return cur.fetchone()[0]



# ────────────────────────────────────────────────────────────────
# TESTING
# ────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    TEST_THREAD_ID = "test-thread-doc-processor"

    print("=" * 70)
    print("TESTING THREAD-SCOPED RETRIEVER")
    print("=" * 70)

    total = count_chunks(TEST_THREAD_ID)
    print(f"Chunks in thread: {total}")

    assert total > 0, "❌ No chunks found — document_processor not working"

    query = "machine learning"

    results = retrieve_documents(
        query=query,
        thread_id=TEST_THREAD_ID,
        top_k=3,
    )

    assert results, "❌ Retriever returned nothing"

    print("\nResults:")
    for i, (text, doc, score) in enumerate(results, 1):
        print(f"{i}. {doc} | similarity={score:.3f}")
        print(text[:200])
        print()

    print("✅ Retriever works correctly")