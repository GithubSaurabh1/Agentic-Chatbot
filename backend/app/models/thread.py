
"""
Thread/Conversation models.
"""

from pydantic import BaseModel, Field
from typing import List, Optional
from datetime import datetime


class Thread(BaseModel):
    """Thread/Conversation metadata."""
    
    id: str
    title: str
    pinned: bool = False
    created_at: datetime
    updated_at: datetime
    message_count: Optional[int] = 0
    
    class Config:
        json_schema_extra = {
            "example": {
                "id": "550e8400-e29b-41d4-a716-446655440000",
                "title": "Machine Learning Discussion",
                "pinned": False,
                "created_at": "2025-02-02T10:00:00Z",
                "updated_at": "2025-02-02T10:30:00Z",
                "message_count": 10
            }
        }


class ThreadListResponse(BaseModel):
    """List of all threads."""
    
    threads: List[Thread]
    total: int
    
    class Config:
        json_schema_extra = {
            "example": {
                "threads": [
                    {
                        "id": "550e8400-e29b-41d4-a716-446655440000",
                        "title": "ML Discussion",
                        "pinned": True,
                        "created_at": "2025-02-02T10:00:00Z",
                        "updated_at": "2025-02-02T10:30:00Z",
                        "message_count": 10
                    }
                ],
                "total": 1
            }
        }


class ThreadCreateRequest(BaseModel):
    """Request to create new thread."""
    
    title: str = Field(
        default="New Conversation",
        max_length=200,
        description="Thread title"
    )


class ThreadUpdateRequest(BaseModel):
    """Request to update thread."""
    
    title: str = Field(
        ...,
        min_length=1,
        max_length=200,
        description="New thread title"
    )