"""Pydantic models for retrieval."""

from typing import Dict, Any, List
from pydantic import BaseModel, Field
from langchain_core.documents import Document


class DocumentScore(BaseModel):
    """Document with relevance score."""
    document: Document
    score: float = Field(ge=0.0, le=1.0, description="Relevance score")
    metadata: Dict[str, Any] = Field(default_factory=dict, description="Additional metadata")
    retrieval_method: str = Field(default="hybrid", description="Method used: vector, keyword, or hybrid")


class RetrievalResult(BaseModel):
    """Retrieval result container."""
    documents: List[DocumentScore] = Field(default_factory=list)
    query: str
    transformed_query: str | None = Field(default=None)
    total_results: int = Field(default=0)
    retrieval_time: float | None = Field(default=None, description="Time taken in seconds")
