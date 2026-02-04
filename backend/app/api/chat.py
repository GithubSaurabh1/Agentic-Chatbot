"""
Chat API endpoints with full error handling.
"""

from fastapi import APIRouter, HTTPException, status
from typing import List
import logging
import time
from app.cache import chat_cache
from app.models.chat import ChatRequest, ChatResponse, MessageHistory
from app.agents.runner import run_chatbot
from app.database import (
    create_conversation,
    save_message,
    get_conversation_messages
)

router = APIRouter()
logger = logging.getLogger(__name__)


@router.post("/", response_model=ChatResponse)
async def chat(request: ChatRequest):
    """
    Main chat endpoint with agent execution.
    
    Features:
    - Auto-creates threads
    - Loads conversation history
    - Executes agent pipeline
    - Saves messages to database
    - Returns synthesized response
    """
    
    start_time = time.time()
    
    try:
        # ─────────────────────────────────────────────
        # 1. Thread Management
        # ─────────────────────────────────────────────
        
        thread_id = request.thread_id
        
        if not thread_id:
            # Create new conversation
            thread_id = create_conversation(title="New Chat")
            logger.info(f"[CHAT] Created new thread: {thread_id}")
        else:
            logger.info(f"[CHAT] Using existing thread: {thread_id}")

        # ─────────────────────────────────────────────
        #  CHECK CACHE
        # ─────────────────────────────────────────────
        
        cached_response = chat_cache.get(request.message, thread_id)
        
        if cached_response:
            logger.info(
                f"[CHAT] ✅ Cache hit! "
                f"Saved {time.time() - start_time:.2f}s"
            )
            
            # Return cached response immediately
            return ChatResponse(**cached_response)
        
        # Cache miss - proceed with normal flow
        logger.info("[CHAT] Cache miss, processing request...")
        
        # ─────────────────────────────────────────────
        # 2. Load Chat History
        # ─────────────────────────────────────────────
        
        messages = get_conversation_messages(thread_id)
        chat_history = [
            {
                "role": msg["role"],
                "content": msg["content"]
            }
            for msg in messages
        ]
        
        logger.info(f"[CHAT] Loaded {len(chat_history)} previous messages")
        
        # ─────────────────────────────────────────────
        # 3. Save User Message
        # ─────────────────────────────────────────────
        
        save_message(
            conversation_id=thread_id,
            role="user",
            content=request.message
        )
        
        # ─────────────────────────────────────────────
        # 4. Run Agent
        # ─────────────────────────────────────────────
        
        logger.info(f"[CHAT] Processing: {request.message[:50]}...")
        
        result = await run_chatbot(
            user_message=request.message,
            thread_id=thread_id,
            chat_history=chat_history
        )
        
        response_text = result.get("response", "")
        
        if not response_text:
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail="Agent returned empty response"
            )
        
        # ─────────────────────────────────────────────
        # 5. Save Assistant Response
        # ─────────────────────────────────────────────
        
        save_message(
            conversation_id=thread_id,
            role="assistant",
            content=response_text,
            metadata={
                "intent": result.get("intent"),
                "plan": result.get("plan"),
                "tool_metrics": result.get("tool_metrics"),
                "execution_time": round(time.time() - start_time, 2),
                "cached": False
            }
        )
        
        # ─────────────────────────────────────────────
        # 6. Build Response
        # ─────────────────────────────────────────────
        
        logger.info(
            f"[CHAT] ✓ Response sent | "
            f"intent={result.get('intent')} | "
            f"time={time.time() - start_time:.2f}s"
        )
        
        return ChatResponse(
            response=response_text,
            thread_id=thread_id,
            intent=result.get("intent"),
            metadata={
                "plan": result.get("plan"),
                "tools_used": [
                    step.get("tool") 
                    for step in result.get("plan", [])
                ],
                "execution_time": round(time.time() - start_time, 2),
                "cached": False
            }
        )

        # ─────────────────────────────────────────────
        # Cache Response
        # ─────────────────────────────────────────────
        
        cacheable_intents = [
            "generative",      # General knowledge
            "real_time_tool",  # Calculator, datetime (deterministic)
        ]
        
        if result.get("intent") in cacheable_intents:
            chat_cache.set(
                message=request.message,
                thread_id=thread_id,
                response_data=response_data,
                ttl=300  # 5 minutes
            )
            logger.info("[CHAT] Response cached for future requests")
        else:
            logger.info(
                f"[CHAT] Not caching (intent={result.get('intent')} "
                f"is non-deterministic)"
            )
        
        # ─────────────────────────────────────────────
        # Log Response
        # ─────────────────────────────────────────────
        
        logger.info(
            f"[CHAT] ✓ Response sent | "
            f"intent={result.get('intent')} | "
            f"time={execution_time:.2f}s"
        )
    
    except HTTPException:
        raise
    
    except Exception as e:
        logger.exception("[CHAT ERROR]")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Chat processing failed: {str(e)}"
        )


@router.get("/{thread_id}/history", response_model=List[MessageHistory])
async def get_history(thread_id: str):
    """Get conversation history for a thread."""
    
    try:
        messages = get_conversation_messages(thread_id)
        
        return [
            MessageHistory(
                id=str(msg["id"]),
                role=msg["role"],
                content=msg["content"],
                metadata=msg.get("metadata"),
                created_at=msg["created_at"]
            )
            for msg in messages
        ]
    
    except Exception as e:
        logger.exception("[HISTORY ERROR]")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=str(e)
        )
@router.get("/cache/stats")
async def get_cache_stats():
    """
    Get cache statistics.
    
    Returns:
    - Current cache size
    - Hit/miss counts
    - Hit rate percentage
    - Eviction count
    """
    return chat_cache.stats()


@router.delete("/cache/clear")
async def clear_cache():
    """
    Clear all cached responses.
    
    Use when:
    - Deploying new version
    - Testing
    - Troubleshooting
    """
    chat_cache.clear()
    return {
        "message": "Cache cleared successfully",
        "stats": chat_cache.stats()
    }


