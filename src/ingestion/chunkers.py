"""Semantic chunking for documents."""

from typing import List
from langchain_core.documents import Document
from pydantic import BaseModel, Field
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_experimental.text_splitter import SemanticChunker
from langchain_openai import OpenAIEmbeddings


class ChunkingConfig(BaseModel):
    """Configuration for document chunking."""
    chunk_size: int = Field(default=1000, ge=100, le=2000)
    chunk_overlap: int = Field(default=200, ge=0, le=500)
    use_semantic: bool = Field(default=True, description="Use semantic chunking")
    semantic_threshold: float = Field(default=0.5, ge=0.0, le=1.0)
    embedding_model: str = Field(default="text-embedding-3-small")


class DocumentChunker:
    """Semantic-aware document chunker."""
    
    def __init__(self, config: ChunkingConfig):
        self.config = config
        self.embeddings: OpenAIEmbeddings | None = None
        
        if self.config.use_semantic:
            self.embeddings = OpenAIEmbeddings(model=self.config.embedding_model)
    
    def chunk_documents(self, documents: List[Document]) -> List[Document]:
        """Chunk documents using semantic or recursive chunking."""
        if self.config.use_semantic and self.embeddings:
            chunker = SemanticChunker(
                embeddings=self.embeddings,
                breakpoint_threshold_type="percentile",
                breakpoint_threshold_amount=self.config.semantic_threshold
            )
        else:
            chunker = RecursiveCharacterTextSplitter(
                chunk_size=self.config.chunk_size,
                chunk_overlap=self.config.chunk_overlap
            )
        
        chunks = chunker.split_documents(documents)
        return chunks
