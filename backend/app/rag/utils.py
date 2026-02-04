import logging
from typing import Tuple, List

logger = logging.getLogger(__name__)


def calculate_optimal_chunk_size(document_length: int) -> Tuple[int, int, int]:
    """
    Calculate optimal chunking parameters based on document size.
    
    Args:
        document_length: Total character count of document
    
    Returns:
        (chunk_size, overlap, top_k)
    
    Logic:
        Small docs  (< 2K):   300 chars, 50 overlap,  3 top-k
        Medium docs (2-10K):  500 chars, 100 overlap, 5 top-k
        Large docs  (10-30K): 800 chars, 150 overlap, 8 top-k
        XL docs     (30K+):   1200 chars, 200 overlap, 10 top-k
    """
    from app.config import settings
    
    if document_length < settings.SMALL_DOC_THRESHOLD:
        chunk_size, overlap, top_k = 300, 50, 3
        doc_type = "small"
    
    elif document_length < settings.MEDIUM_DOC_THRESHOLD:
        chunk_size, overlap, top_k = 500, 100, 5
        doc_type = "medium"
    
    elif document_length < settings.LARGE_DOC_THRESHOLD:
        chunk_size, overlap, top_k = 800, 150, 8
        doc_type = "large"
    
    else:
        chunk_size, overlap, top_k = 1200, 200, 10
        doc_type = "extra-large"
    
    logger.info(
        f"[ADAPTIVE] Document: {document_length:,} chars → {doc_type} "
        f"(chunk={chunk_size}, overlap={overlap}, top_k={top_k})"
    )
    
    return chunk_size, overlap, top_k


def estimate_page_numbers(
    chunk_idx: int,
    total_chunks: int,
    total_pages: int
) -> List[int]:
    """
    Estimate which pages a chunk comes from.
    
    Useful for showing users: "From pages 23-25 of report.pdf"
    """
    if total_pages <= 1:
        return [1]
    
    chunks_per_page = total_chunks / total_pages
    start_page = max(1, int(chunk_idx / chunks_per_page) + 1)
    end_page = min(total_pages, int((chunk_idx + 1) / chunks_per_page) + 1)
    
    return list(range(start_page, end_page + 1))


def estimate_tokens(text: str) -> int:
    """
    Rough token count estimation.
    Rule of thumb: 1 token ≈ 4 characters
    """
    return len(text) // 4