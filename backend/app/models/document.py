"""
Document models for upload and management.
"""

from pydantic import BaseModel, Field
from typing import Optional, List
from datetime import datetime


class DocumentUploadResponse(BaseModel):
    """Response after document upload."""
    
    message: str = Field(..., description="Upload status message")
    filename: str = Field(..., description="Original filename")
    thread_id: str = Field(..., description="Thread this document belongs to")
    chunks: int = Field(..., description="Number of chunks created")
    file_size: int = Field(..., description="File size in bytes")
    status: str = Field(..., description="Processing status")
    
    class Config:
        json_schema_extra = {
            "example": {
                "message": "Indexed 45 chunks from 'report.pdf'",
                "filename": "report.pdf",
                "thread_id": "550e8400-e29b-41d4-a716-446655440000",
                "chunks": 45,
                "file_size": 524288,
                "status": "processed"
            }
        }


class DocumentInfo(BaseModel):
    """Information about a stored document."""
    
    name: str = Field(..., description="Document name")
    chunks: int = Field(..., description="Number of chunks")
    uploaded_at: Optional[datetime] = None
    
    class Config:
        json_schema_extra = {
            "example": {
                "name": "report.pdf",
                "chunks": 45,
                "uploaded_at": "2025-02-02T10:30:00Z"
            }
        }


class DocumentListResponse(BaseModel):
    """List of documents in a thread."""
    
    thread_id: str
    documents: List[DocumentInfo]
    total: int
    
    class Config:
        json_schema_extra = {
            "example": {
                "thread_id": "550e8400-e29b-41d4-a716-446655440000",
                "documents": [
                    {"name": "report.pdf", "chunks": 45},
                    {"name": "guide.txt", "chunks": 12}
                ],
                "total": 2
            }
        }