
"""
Document upload and management API.
"""

from fastapi import APIRouter, UploadFile, File, HTTPException, status, Form
from typing import List
import os
import logging
import re
from pathlib import Path

from app.config import settings
from app.rag.document_processor import load_document, delete_document
from app.database import get_db
from app.models.document import (
    DocumentUploadResponse,
    DocumentInfo,
    DocumentListResponse
)

router = APIRouter()
logger = logging.getLogger(__name__)


def sanitize_filename(filename: str) -> str:
    """Sanitize filename to prevent path traversal."""
    name = os.path.basename(filename)
    name = re.sub(r'[^a-zA-Z0-9._-]', '_', name)
    return name


@router.post("/upload", response_model=DocumentUploadResponse)
async def upload_document(
    file: UploadFile = File(...),
    thread_id: str = Form(...)
):
    """
    Upload and process a document for RAG.
    
    Supports: PDF, TXT
    Max size: Configurable (default 10MB)
    """
    
    try:
        # ─────────────────────────────────────────────
        # 1. Validation
        # ─────────────────────────────────────────────
        
        if not thread_id or not re.match(r'^[a-zA-Z0-9_-]+$', thread_id):
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Valid thread_id is required"
            )
        
        if not file.filename:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Uploaded file must have a filename",
            )
        
        safe_filename = sanitize_filename(file.filename)
        
        # Check file extension
        file_ext = Path(safe_filename).suffix.lower()
        if file_ext not in settings.ALLOWED_EXTENSIONS:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"Unsupported file type. Allowed: {settings.ALLOWED_EXTENSIONS}"
            )
        
        # Check file size
        content = await file.read()
        file_size = len(content)
        
        max_bytes = settings.MAX_UPLOAD_SIZE_MB * 1024 * 1024
        if file_size > max_bytes:
            raise HTTPException(
                status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
                detail=f"File too large. Max: {settings.MAX_UPLOAD_SIZE_MB}MB"
            )
        
        logger.info(
            f"[UPLOAD] Received {safe_filename} "
            f"({file_size:,} bytes) for thread {thread_id}"
        )
        
        # ─────────────────────────────────────────────
        # 2. Save File
        # ─────────────────────────────────────────────
        
        file_path = os.path.join(
            settings.UPLOAD_DIR,
            f"{thread_id}_{safe_filename}"
        )
        
        with open(file_path, "wb") as f:
            f.write(content)
        
        logger.info(f"[UPLOAD] Saved to: {file_path}")
        
        # ─────────────────────────────────────────────
        # 3. Process Document
        # ─────────────────────────────────────────────
        
        success, message = load_document(
            file_path=file_path,
            thread_id=thread_id,
            doc_name=safe_filename
        )
        
        if not success:
            # Cleanup on failure
            if os.path.exists(file_path):
                os.unlink(file_path)
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail=f"Document processing failed: {message}"
            )
        
        # Extract chunk count from message
        import re
        chunk_match = re.search(r'(\d+)\s+chunks', message)
        chunks = int(chunk_match.group(1)) if chunk_match else 0
        
        logger.info(f"[UPLOAD] ✓ Processed: {safe_filename} ({chunks} chunks)")
        
        return DocumentUploadResponse(
            message=message,
            filename=safe_filename,
            thread_id=thread_id,
            chunks=chunks,
            file_size=file_size,
            status="processed"
        )
    
    except HTTPException:
        raise
    
    except Exception as e:
        logger.exception("[UPLOAD ERROR]")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=str(e)
        )


@router.get("/list/{thread_id}", response_model=DocumentListResponse)
async def list_documents(thread_id: str):
    """Get all documents for a thread."""
    
    if not re.match(r'^[a-zA-Z0-9_-]+$', thread_id):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Invalid thread_id"
        )
    
    try:
        with get_db() as conn:
            with conn.cursor() as cur:
                cur.execute("""
                    SELECT DISTINCT document_name, COUNT(*) as chunks
                    FROM document_chunks
                    WHERE thread_id = %s
                    GROUP BY document_name
                    ORDER BY document_name
                """, (thread_id,))
                
                docs = cur.fetchall()
        
        documents = [
            DocumentInfo(name=doc[0], chunks=doc[1])
            for doc in docs
        ]
        
        return DocumentListResponse(
            thread_id=thread_id,
            documents=documents,
            total=len(documents)
        )
    
    except Exception as e:
        logger.exception("[LIST ERROR]")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=str(e)
        )


@router.delete("/{thread_id}/{doc_name}")
async def delete_doc(thread_id: str, doc_name: str):
    """Delete a document from a thread."""
    
    if not re.match(r'^[a-zA-Z0-9_-]+$', thread_id):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Invalid thread_id"
        )
    
    safe_doc_name = sanitize_filename(doc_name)
    
    try:
        success, message = delete_document(thread_id, safe_doc_name)
        
        if not success:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=message
            )
        
        # Try to delete physical file
        file_path = os.path.join(
            settings.UPLOAD_DIR,
            f"{thread_id}_{safe_doc_name}"
        )
        if os.path.exists(file_path):
            os.unlink(file_path)
            logger.info(f"[DELETE] Removed file: {file_path}")
        
        return {
            "message": message,
            "thread_id": thread_id,
            "document": doc_name
        }
    
    except HTTPException:
        raise
    
    except Exception as e:
        logger.exception("[DELETE DOC ERROR]")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=str(e)
        )