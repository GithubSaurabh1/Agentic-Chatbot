"""
Document loading and processing with SEMANTIC CHUNKING (PRODUCTION).

Guarantees:
- Thread isolation (no document leakage)
- Context-safe chunking (no page-boundary cuts)
- Batch embedding + batch DB insert
- Memory safety for large files
- PDF metadata extraction (ISBN, title, author)
"""

from langchain_community.document_loaders import PyPDFLoader, TextLoader
from typing import Tuple, Dict, Any
import uuid
import os
import logging
from psycopg2.extras import execute_batch
from psycopg2.extras import Json
from app.config import settings
from app.database import get_db
from app.rag.embeddings import get_embeddings_batch
from app.rag.semantic_chunker import semantic_chunk
from app.rag.utils import calculate_optimal_chunk_size, estimate_page_numbers
from app.rag.metadata_extractor import extract_pdf_metadata, get_document_info_string

# ───────────────────────────────────────────────
# CONFIG
# ───────────────────────────────────────────────

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# ~125k tokens safety cap
MAX_CHAR_LIMIT = 500000


# ───────────────────────────────────────────────
# INGEST DOCUMENT
# ───────────────────────────────────────────────

def load_document(
    *,
    file_path: str,
    thread_id: str,
    doc_name: str | None = None
) -> Tuple[bool, str]:
    """
    ENHANCED: Adaptive chunking for documents of any size.

    Args:
        file_path: PDF or TXT file
        thread_id: REQUIRED (thread isolation)
        doc_name: Optional display name

    Returns:
        (success, message)
    """

    try:
        if not os.path.exists(file_path):
            return False, "File does not exist."

        # 1️⃣ Load pages
        if file_path.lower().endswith(".pdf"):
            loader = PyPDFLoader(file_path)
        elif file_path.lower().endswith(".txt"):
            loader = TextLoader(file_path, encoding="utf-8")
        else:
            return False, "Unsupported file type (PDF/TXT only)."

        pages = loader.load()
        if not pages:
            return False, "Document is empty."

        doc_name = doc_name or os.path.basename(file_path)
        logger.info(f"[DOC] Loaded {len(pages)} pages from {doc_name}")

        # 2️⃣ Extract PDF metadata (ISBN, title, author, etc.)
        doc_metadata = {}
        if file_path.lower().endswith(".pdf"):
            doc_metadata = extract_pdf_metadata(file_path)
            doc_info = get_document_info_string(doc_metadata)
            logger.info(f"[DOC] Metadata: {doc_info}")
        else:
            doc_metadata = {
                "file_name": doc_name,
                "page_count": len(pages),
            }

        # 3️⃣ Join pages (context-safe)
        full_text = "\n".join(p.page_content for p in pages)
        doc_length = len(full_text)

        if doc_length > MAX_CHAR_LIMIT:
            return False, f"Document too large ({doc_length} chars). Max: {MAX_CHAR_LIMIT}"

        # 4️⃣ ADAPTIVE SIZING ⭐
        chunk_size, overlap, _ = calculate_optimal_chunk_size(doc_length)

        logger.info(f"[DOC] Document size: {doc_length} chars")
        logger.info(f"[DOC] Using adaptive settings: chunk_size={chunk_size}, overlap={overlap}")

         # 5️⃣ Semantic chunking with adaptive size
        chunks = semantic_chunk(
            full_text,
            target_chunk_size=chunk_size,
            overlap_sentences=1,  # FIXED: overlap from utils is chars (e.g. 50), we need sentences (1)
            similarity_threshold=settings.SEMANTIC_THRESHOLD,
        )

        if not chunks:
            return False, "Failed to create semantic chunks."

        logger.info(f"[DOC] Created {len(chunks)} semantic chunks")
        for i, c in enumerate(chunks[:5]):
            logger.info(f"[CHUNK {i}] {c[:50]}...")

        # 4️⃣ Embeddings (batch)
        embeddings = get_embeddings_batch(chunks)

        # 6️⃣ Batch insert with document metadata
        rows = []
        for idx, (chunk_text, embedding) in enumerate(zip(chunks, embeddings)):
            # Build chunk metadata including document-level info
            chunk_metadata = {
                "source": doc_name,
                "chunk_index": idx,
                "total_chunks": len(chunks),
                "chunk_method": "semantic_adaptive",
                "char_len": len(chunk_text),
                "page_numbers": estimate_page_numbers(idx, len(chunks), len(pages)),
                "chunk_size_used": chunk_size,
            }
            
            # Add document-level metadata (ISBN, title, author, etc.)
            if doc_metadata:
                if doc_metadata.get("isbn"):
                    chunk_metadata["isbn"] = doc_metadata["isbn"]
                if doc_metadata.get("title"):
                    chunk_metadata["title"] = doc_metadata["title"]
                if doc_metadata.get("author"):
                    chunk_metadata["author"] = doc_metadata["author"]
                if doc_metadata.get("page_count"):
                    chunk_metadata["total_pages"] = doc_metadata["page_count"]
            
            rows.append((
                str(uuid.uuid4()),          # id
                thread_id,                  # thread_id
                doc_name,                   # document_name
                file_path,                  # file_path
                chunk_text,                 # chunk_text
                embedding.tolist(),         # embedding
                Json(chunk_metadata)        # metadata with document info
            ))


        with get_db() as conn:
            with conn.cursor() as cur:
                execute_batch(
                    cur,
                    """
                    INSERT INTO document_chunks (
                        id,
                        thread_id,
                        document_name,
                        file_path,
                        chunk_text,
                        embedding,
                        metadata
                    )
                    VALUES (%s, %s, %s, %s, %s, %s::vector, %s)
                    """,
                    rows,
                    page_size=100,
                )
                conn.commit()

        logger.info(f"[DOC] ✓ Indexed {len(rows)} chunks for thread {thread_id}")
        return True, f"Indexed {len(rows)} chunks from '{doc_name}'"

    except Exception as e:
        logger.exception("[DOC ERROR]")
        return False, str(e)


# ───────────────────────────────────────────────
# DELETE DOCUMENT (THREAD-SCOPED)
# ───────────────────────────────────────────────

def delete_document(thread_id: str, doc_name: str) -> Tuple[bool, str]:
    try:
        with get_db() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    DELETE FROM document_chunks
                    WHERE thread_id = %s AND document_name = %s
                    """,
                    (thread_id, doc_name),
                )
                deleted = cur.rowcount
                conn.commit()

        return (True, f"Deleted {deleted} chunks") if deleted else (False, "Not found")

    except Exception as e:
        return False, str(e)

if __name__ == "__main__":
    from app.rag.retriever import retrieve_documents, count_chunks
    import tempfile
    import os

    TEST_THREAD_ID = "test-thread-doc-processor"

    print("=" * 70)
    print("TESTING DOCUMENT PROCESSOR")
    print("=" * 70)

    test_text = """
Machine Learning Overview

Machine learning is a subset of artificial intelligence.
Deep learning uses neural networks.
Natural language processing deals with text.
    """.strip()

    # ─────────────────────────────────────────────
    # 1️⃣ Create temp document
    # ─────────────────────────────────────────────
    with tempfile.NamedTemporaryFile(
        mode="w",
        suffix=".txt",
        delete=False,
        encoding="utf-8"
    ) as f:
        f.write(test_text)
        path = f.name

    try:
        # ─────────────────────────────────────────────
        # 2️⃣ Load document
        # ─────────────────────────────────────────────
        success, msg = load_document(
            file_path=path,
            thread_id=TEST_THREAD_ID,
            doc_name="ml_test_doc"
        )

        print("Success:", success)
        print("Message:", msg)

        assert success is True, "❌ Document processing failed"
        print("✅ Document processor works correctly")

        # ─────────────────────────────────────────────
        # 3️⃣ Verify chunks exist
        # ─────────────────────────────────────────────
        print("\n" + "=" * 70)
        print("TESTING THREAD-SCOPED RETRIEVER")
        print("=" * 70)

        total = count_chunks(TEST_THREAD_ID)
        print(f"Chunks in thread: {total}")

        assert total > 0, "❌ No chunks found — document_processor not working"

        # ─────────────────────────────────────────────
        # 4️⃣ Retrieve documents
        # ─────────────────────────────────────────────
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

    finally:
        # ─────────────────────────────────────────────
        # 5️⃣ Cleanup
        # ─────────────────────────────────────────────
        if os.path.exists(path):
            os.unlink(path)
