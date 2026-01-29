"""Hybrid embeddings (dense + sparse)."""

from typing import List, Dict, Any
from pydantic import BaseModel, Field
from langchain_openai import OpenAIEmbeddings
from rank_bm25 import BM25Okapi
import numpy as np


class EmbeddingConfig(BaseModel):
    """Configuration for embeddings."""
    dense_model: str = Field(default="text-embedding-3-small")
    dense_dim: int = Field(default=1536)
    use_sparse: bool = Field(default=True, description="Use BM25 for sparse embeddings")


class HybridEmbedder:
    """Dense + Sparse (BM25) embeddings."""
    
    def __init__(self, config: EmbeddingConfig):
        self.config = config
        self.dense_embeddings = OpenAIEmbeddings(model=config.dense_model)
        self.bm25: BM25Okapi | None = None
        self.tokenized_docs: List[List[str]] = []
        self.doc_ids: List[str] = []
    
    def fit_bm25(self, documents: List[str], doc_ids: List[str] | None = None) -> None:
        """Fit BM25 on documents."""
        if not self.config.use_sparse:
            return
        
        # Tokenize documents
        self.tokenized_docs = [doc.lower().split() for doc in documents]
        self.bm25 = BM25Okapi(self.tokenized_docs)
        
        # Store document IDs for mapping
        if doc_ids:
            self.doc_ids = doc_ids
        else:
            self.doc_ids = [str(i) for i in range(len(documents))]
    
    def embed_dense(self, texts: List[str]) -> List[List[float]]:
        """Generate dense embeddings."""
        return self.dense_embeddings.embed_documents(texts)
    
    def embed_query_dense(self, query: str) -> List[float]:
        """Generate dense embedding for a single query."""
        return self.dense_embeddings.embed_query(query)
    
    def embed_sparse(self, query: str, top_k: int = 10) -> Dict[str, float]:
        """Generate sparse BM25 scores for query."""
        if not self.bm25:
            return {}
        
        tokenized_query = query.lower().split()
        scores = self.bm25.get_scores(tokenized_query)
        
        # Return top-k indices with scores
        top_indices = np.argsort(scores)[-top_k:][::-1]
        result = {}
        for idx in top_indices:
            if scores[idx] > 0 and idx < len(self.doc_ids):
                doc_id = self.doc_ids[idx]
                result[doc_id] = float(scores[idx])
        
        return result
    
    def get_bm25_scores(self, query: str) -> np.ndarray:
        """Get all BM25 scores for a query."""
        if not self.bm25:
            return np.array([])
        
        tokenized_query = query.lower().split()
        return self.bm25.get_scores(tokenized_query)
