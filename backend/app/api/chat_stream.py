from fastapi import APIRouter, Request, HTTPException
from fastapi.responses import StreamingResponse
import json
import logging

from app.models.chat import ChatRequest
from app.agents.runner_stream import stream_chatbot
from app.database import create_conversation, get_conversation_messages

router = APIRouter()
logger = logging.getLogger(__name__)


@router.post("/stream")
async def chat_stream(request: Request, payload: ChatRequest):
    """
    Stream agent responses using Server-Sent Events (SSE).
    Supports client-side cancellation.
    """

    try:
        thread_id = payload.thread_id
        if not thread_id:
            thread_id = create_conversation("New Conversation")

        messages = get_conversation_messages(thread_id)
        chat_history = [
            {"role": m["role"], "content": m["content"]}
            for m in messages
        ]

        async def event_generator():
            try:
                async for event in stream_chatbot(
                    user_message=payload.message,
                    thread_id=thread_id,
                    chat_history=chat_history,
                ):
                    # 🚨 Detect client disconnect
                    if await request.is_disconnected():
                        logger.info("[STREAM] Client disconnected — cancelling agent")
                        break

                    yield f"data: {json.dumps(event)}\n\n"

            finally:
                # Ensures generator cleanup triggers cancellation
                logger.debug("[STREAM] Generator closed")

        return StreamingResponse(
            event_generator(),
            media_type="text/event-stream",
        )

    except Exception as e:
        logger.exception("[STREAM ERROR]")
        raise HTTPException(
            status_code=500,
            detail=str(e),
        )

