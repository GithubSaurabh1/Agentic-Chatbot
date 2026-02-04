"""
Chat request / response models.

Aligned with:
- LangGraph agent runtime
- Multi-step planning
- Tool execution + metrics
- Future streaming support (non-breaking)
"""

from pydantic import BaseModel, Field
from typing import Optional, Dict, Any, List
from datetime import datetime


# ───────────────────────────────────────────────────────────────
# REQUEST MODELS
# ───────────────────────────────────────────────────────────────

class ChatRequest(BaseModel):
    """
    Request model for chat endpoint.
    """

    message: str = Field(
        ...,
        min_length=1,
        max_length=4000,
        description="User message (1–4000 characters)"
    )

    thread_id: Optional[str] = Field(
        None,
        description="Conversation thread ID (auto-created if omitted)"
    )

    class Config:
        json_schema_extra = {
            "example": {
                "message": "Explain transformers in simple terms",
                "thread_id": "550e8400-e29b-41d4-a716-446655440000",
            }
        }


# ───────────────────────────────────────────────────────────────
# RESPONSE MODELS
# ───────────────────────────────────────────────────────────────

class ChatResponse(BaseModel):
    """
    Response model returned by the chat endpoint.

    NOTE:
    - `response` maps directly to agent `final_response`
    - `metadata` is intentionally flexible for agent evolution
    """

    response: str = Field(
        ...,
        description="Final assistant response"
    )

    thread_id: str = Field(
        ...,
        description="Conversation thread ID"
    )

    intent: Optional[str] = Field(
        None,
        description="Detected intent (generative, document_rag, web_search, etc.)"
    )

    metadata: Optional[Dict[str, Any]] = Field(
        None,
        description=(
            "Execution metadata such as plan, tools used, "
            "tool metrics, execution time"
        )
    )

    class Config:
        json_schema_extra = {
            "example": {
                "response": "Transformers are neural networks that use attention...",
                "thread_id": "550e8400-e29b-41d4-a716-446655440000",
                "intent": "generative",
                "metadata": {
                    "plan": [
                        {"tool": "direct_llm", "args": {"query": "..."}}
                    ],
                    "tools_used": ["direct_llm"],
                    "execution_time": 1.42
                }
            }
        }


# ───────────────────────────────────────────────────────────────
# HISTORY MODELS
# ───────────────────────────────────────────────────────────────

class MessageHistory(BaseModel):
    """
    Single message in a conversation history.
    """

    id: str

    role: str = Field(
        ...,
        pattern="^(user|assistant|system|tool)$",
        description="Message role"
    )

    content: str = Field(
        ...,
        description="Message content"
    )

    metadata: Optional[Dict[str, Any]] = Field(
        None,
        description="Optional message metadata"
    )

    created_at: datetime

    class Config:
        json_schema_extra = {
            "example": {
                "id": "c1a5d2f4-9e7a-4b2c-8c0e-6f7c9a8b1234",
                "role": "assistant",
                "content": "Machine learning is a subset of AI...",
                "metadata": {"intent": "generative"},
                "created_at": "2025-02-02T10:32:00Z"
            }
        }
