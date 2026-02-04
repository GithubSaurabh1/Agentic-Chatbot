
"""
Thread/Conversation management API.
"""

from fastapi import APIRouter, HTTPException, status
import logging

from app.database import (
    get_all_conversations,
    create_conversation,
    delete_conversation,
    update_conversation_title,
    toggle_conversation_pin,
    get_conversation_messages
)
from app.models.thread import (
    Thread,
    ThreadListResponse,
    ThreadCreateRequest,
    ThreadUpdateRequest
)

router = APIRouter()
logger = logging.getLogger(__name__)


@router.get("/", response_model=ThreadListResponse)
async def get_threads():
    """Get all conversation threads."""
    
    try:
        conversations = get_all_conversations()
        
        threads = []
        for conv in conversations:
            # Get message count
            messages = get_conversation_messages(str(conv["id"]))
            
            threads.append(Thread(
                id=str(conv["id"]),
                title=conv["title"],
                pinned=conv["pinned"],
                created_at=conv["created_at"],
                updated_at=conv["updated_at"],
                message_count=len(messages)
            ))
        
        return ThreadListResponse(
            threads=threads,
            total=len(threads)
        )
    
    except Exception as e:
        logger.exception("[LIST THREADS ERROR]")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=str(e)
        )


@router.get("/{thread_id}", response_model=Thread)
async def get_thread(thread_id: str):
    """Get a specific thread with metadata."""
    
    try:
        conversations = get_all_conversations()
        
        # Find the thread
        thread_data = next(
            (c for c in conversations if str(c["id"]) == thread_id),
            None
        )
        
        if not thread_data:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Thread {thread_id} not found"
            )
        
        # Get message count
        messages = get_conversation_messages(thread_id)
        
        return Thread(
            id=str(thread_data["id"]),
            title=thread_data["title"],
            pinned=thread_data["pinned"],
            created_at=thread_data["created_at"],
            updated_at=thread_data["updated_at"],
            message_count=len(messages)
        )
    
    except HTTPException:
        raise
    
    except Exception as e:
        logger.exception("[GET THREAD ERROR]")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=str(e)
        )


@router.post("/", response_model=Thread)
async def create_thread(request: ThreadCreateRequest):
    """Create a new conversation thread."""
    
    try:
        thread_id = create_conversation(request.title)
        
        # Get the created thread
        conversations = get_all_conversations()
        thread_data = next(
            (c for c in conversations if str(c["id"]) == thread_id),
            None
        )
        
        if not thread_data:
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail="Failed to retrieve created thread"
            )
        
        return Thread(
            id=str(thread_data["id"]),
            title=thread_data["title"],
            pinned=thread_data["pinned"],
            created_at=thread_data["created_at"],
            updated_at=thread_data["updated_at"],
            message_count=0
        )
    
    except Exception as e:
        logger.exception("[CREATE THREAD ERROR]")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=str(e)
        )


@router.patch("/{thread_id}/title")
async def update_title(thread_id: str, request: ThreadUpdateRequest):
    """Update thread title."""
    
    try:
        update_conversation_title(thread_id, request.title)
        
        return {
            "message": "Title updated successfully",
            "thread_id": thread_id,
            "title": request.title
        }
    
    except Exception as e:
        logger.exception("[UPDATE TITLE ERROR]")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=str(e)
        )


@router.patch("/{thread_id}/pin")
async def toggle_pin(thread_id: str):
    """Toggle thread pin status."""
    
    try:
        pinned = toggle_conversation_pin(thread_id)
        
        return {
            "message": "Pinned" if pinned else "Unpinned",
            "thread_id": thread_id,
            "pinned": pinned
        }
    
    except Exception as e:
        logger.exception("[TOGGLE PIN ERROR]")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=str(e)
        )


@router.delete("/{thread_id}")
async def delete_thread(thread_id: str):
    """Delete a conversation thread and all associated data."""
    
    try:
        # Delete from database
        delete_conversation(thread_id)
        
        # Try to clean up associated documents
        from app.rag.document_processor import delete_document
        from app.database import get_db
        
        with get_db() as conn:
            with conn.cursor() as cur:
                cur.execute("""
                    SELECT DISTINCT document_name
                    FROM document_chunks
                    WHERE thread_id = %s
                """, (thread_id,))
                
                docs = cur.fetchall()
        
        # Delete each document
        for (doc_name,) in docs:
            delete_document(thread_id, doc_name)
        
        logger.info(f"[DELETE] Removed thread {thread_id} and {len(docs)} documents")
        
        return {
            "message": "Thread deleted successfully",
            "thread_id": thread_id,
            "documents_removed": len(docs)
        }
    
    except Exception as e:
        logger.exception("[DELETE THREAD ERROR]")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=str(e)
        )
