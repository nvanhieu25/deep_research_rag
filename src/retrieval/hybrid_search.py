"""Hybrid search (vector + keyword)."""

from typing import List, Dict, Any, Optional
import time
from pydantic import BaseModel, Field
from langchain_core.documents import Document
from qdrant_client import QdrantClient
from qdrant_client.http import models as qdrant_models
import numpy as np

from ..ingestion.embedders import HybridEmbedder
from .models import RetrievalResult, DocumentScore


class HybridSearchConfig(BaseModel):
    """Configuration for hybrid search."""
    vector_weight: float = Field(default=0.7, ge=0.0, le=1.0, description="Weight for vector search")
    keyword_weight: float = Field(default=0.3, ge=0.0, le=1.0, description="Weight for keyword search")
    top_k: int = Field(default=10, ge=1, le=50, description="Number of results to return")
    score_threshold: float = Field(default=0.0, ge=0.0, le=1.0, description="Minimum score threshold")


class HybridRetriever:
    """Hybrid vector + keyword search."""
    
    def __init__(
        self,
        qdrant_client: QdrantClient,
        collection_name: str,
        embedder: HybridEmbedder,
        config: HybridSearchConfig
    ):
        self.client = qdrant_client
        self.collection_name = collection_name
        self.embedder = embedder
        self.config = config
    
    def search(
        self,
        query: str,
        filter_dict: Dict[str, Any] | None = None
    ) -> RetrievalResult:
        """Perform hybrid search."""
        start_time = time.time()
        
        # 1. Dense vector search
        query_vector = self.embedder.embed_query_dense(query)
        vector_results = self.client.query_points(
            collection_name=self.collection_name,
            query_vector=query_vector,
            limit=self.config.top_k * 2,  # Get more for combination
            query_filter=self._build_filter(filter_dict) if filter_dict else None
        )
        
        # 2. Sparse BM25 search
        bm25_scores = self.embedder.get_bm25_scores(query)
        bm25_top_indices = np.argsort(bm25_scores)[-self.config.top_k * 2:][::-1] if len(bm25_scores) > 0 else []
        
        # 3. Combine scores
        combined_results = self._combine_scores(
            vector_results.points if hasattr(vector_results, 'points') else list(vector_results),
            bm25_top_indices,
            bm25_scores
        )
        
        # 4. Sort and filter by threshold
        combined_results.sort(key=lambda x: x["score"], reverse=True)
        filtered_results = [
            r for r in combined_results 
            if r["score"] >= self.config.score_threshold
        ]
        top_results = filtered_results[:self.config.top_k]
        
        # 5. Convert to DocumentScore objects
        document_scores = []
        for result in top_results:
            point = result["point"]
            payload = point.payload if hasattr(point, 'payload') else {}
            doc = Document(
                page_content=payload.get("text", payload.get("page_content", "")),
                metadata=payload.get("metadata", {})
            )
            document_scores.append(DocumentScore(
                document=doc,
                score=result["score"],
                metadata=result.get("metadata", {}),
                retrieval_method="hybrid"
            ))
        
        retrieval_time = time.time() - start_time
        
        return RetrievalResult(
            documents=document_scores,
            query=query,
            total_results=len(document_scores),
            retrieval_time=retrieval_time
        )
    
    def _combine_scores(
        self,
        vector_points: List[Any],
        bm25_indices: np.ndarray,
        bm25_scores: np.ndarray
    ) -> List[Dict[str, Any]]:
        """Combine vector and BM25 scores."""
        # Normalize vector scores (assuming cosine similarity, range [-1, 1] or [0, 1])
        vector_scores = {}
        for point in vector_points:
            point_id = point.id if hasattr(point, 'id') else str(point)
            score = point.score if hasattr(point, 'score') else 0.0
            # Normalize to [0, 1] if needed (assuming cosine similarity)
            normalized_score = (score + 1) / 2 if score < 0 else score
            vector_scores[point_id] = normalized_score
        
        max_vector_score = max(vector_scores.values()) if vector_scores else 1.0
        
        # Normalize BM25 scores
        max_bm25_score = max(bm25_scores) if len(bm25_scores) > 0 and max(bm25_scores) > 0 else 1.0
        
        # Create a mapping from document index to point ID
        # This is a simplified approach - in production, you'd need proper ID mapping
        combined = {}
        
        # Process vector results
        for point in vector_points:
            point_id = point.id if hasattr(point, 'id') else str(point)
            vector_score = vector_scores.get(point_id, 0.0)
            vector_score_norm = (vector_score / max_vector_score) if max_vector_score > 0 else 0
            
            # Try to find corresponding BM25 score
            # Note: This requires proper ID mapping in production
            bm25_score_norm = 0.0
            
            combined_score = (
                self.config.vector_weight * vector_score_norm +
                self.config.keyword_weight * bm25_score_norm
            )
            
            combined[point_id] = {
                "point": point,
                "score": combined_score,
                "vector_score": vector_score_norm,
                "bm25_score": bm25_score_norm,
                "metadata": {}
            }
        
        # Add BM25-only results if they're not in vector results
        # This is a simplified version - proper implementation needs ID mapping
        for idx in bm25_indices:
            if idx < len(bm25_scores) and bm25_scores[idx] > 0:
                bm25_score_norm = (bm25_scores[idx] / max_bm25_score) if max_bm25_score > 0 else 0
                # In production, map index to point ID
                # For now, we'll skip BM25-only results without vector match
        
        return list(combined.values())
    
    def _build_filter(self, filter_dict: Dict[str, Any]) -> qdrant_models.Filter | None:
        """Build Qdrant filter from dict."""
        if not filter_dict:
            return None
        
        # Simple filter building - can be extended
        conditions = []
        for key, value in filter_dict.items():
            if isinstance(value, (str, int, float, bool)):
                conditions.append(
                    qdrant_models.FieldCondition(
                        key=f"metadata.{key}",
                        match=qdrant_models.MatchValue(value=value)
                    )
                )
        
        if not conditions:
            return None
        
        if len(conditions) == 1:
            return qdrant_models.Filter(must=conditions)
        else:
            return qdrant_models.Filter(must=conditions)
