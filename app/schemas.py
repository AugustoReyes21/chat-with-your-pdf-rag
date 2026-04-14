from __future__ import annotations

from pydantic import BaseModel, Field


class UploadResponse(BaseModel):
    document_id: str
    filename: str
    total_pages: int
    total_chunks: int
    chunk_size: int
    chunk_overlap: int
    embedding_model: str
    vector_store: str
    processing_seconds: float
    text_preview: str


class AskRequest(BaseModel):
    document_id: str = Field(..., min_length=1)
    question: str = Field(..., min_length=3)
    top_k: int = Field(default=3, ge=1, le=8)


class RetrievedChunk(BaseModel):
    chunk_id: str
    page_number: int
    score: float
    text: str


class AskResponse(BaseModel):
    answer: str
    enough_context: bool
    question: str
    retrieved_chunks: list[RetrievedChunk]
    chat_model: str

