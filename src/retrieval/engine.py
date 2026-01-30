"""Advanced retrieval engine with hybrid search and reranking."""

from typing import List, Dict, Any, Optional
import time
import logging
from pydantic import BaseModel, Field
from langchain_core.documents import Document
from qdrant_client import QdrantClient
from qdrant_client.http import models as qdrant_models
from qdrant_client.http.models import SparseVector
import numpy as np

from ..ingestion.embedders import HybridEmbedder
from .models import RetrievalResult, DocumentScore
from .reranker import CrossEncoderReranker, RerankerConfig

logger = logging.getLogger(__name__)


class RetrievalEngineConfig(BaseModel):
    """Configuration for retrieval engine."""
    # Hybrid search config
    alpha: float = Field(
        default=0.7,
        ge=0.0,
        le=1.0,
        description="Weight for dense/semantic search (1-alpha for sparse/keyword search)"
    )
    top_k_initial: int = Field(
        default=20,
        ge=1,
        le=100,
        description="Number of initial results before reranking"
    )
    score_threshold: float = Field(
        default=0.0,
        ge=0.0,
        le=1.0,
        description="Minimum score threshold"
    )
    
    # Reranking config
    use_reranking: bool = Field(default=True, description="Enable reranking")
    reranker_model: str = Field(
        default="cross-encoder/ms-marco-MiniLM-L-6-v2",
        description="Cross-encoder model for reranking"
    )
    top_k_final: int = Field(
        default=5,
        ge=1,
        le=20,
        description="Number of final results after reranking"
    )
    reranker_batch_size: int = Field(default=32, description="Batch size for reranking")


class RetrievalEngine:
    """Advanced retrieval engine with hybrid search and reranking."""
    
    def __init__(
        self,
        qdrant_client: QdrantClient,
        collection_name: str,
        embedder: HybridEmbedder,
        config: RetrievalEngineConfig | None = None
    ):
        """Initialize retrieval engine.
        
        Args:
            qdrant_client: Qdrant client instance
            collection_name: Name of the Qdrant collection
            embedder: HybridEmbedder for generating embeddings
            config: Engine configuration
        """
        self.client = qdrant_client
        self.collection_name = collection_name
        self.embedder = embedder
        self.config = config or RetrievalEngineConfig()
        
        # Initialize reranker if enabled
        self.reranker: CrossEncoderReranker | None = None
        if self.config.use_reranking:
            reranker_config = RerankerConfig(
                model_name=self.config.reranker_model,
                top_k=self.config.top_k_final,
                batch_size=self.config.reranker_batch_size
            )
            self.reranker = CrossEncoderReranker(reranker_config)
    
    def _generate_sparse_query_vector(
        self,
        query: str,
        vocab_size: int = 10000
    ) -> SparseVector:
        """Generate sparse query vector from query terms.
        
        This creates a sparse vector representation of the query using term frequencies.
        In a production system, you'd want to use the same vocabulary as during ingestion.
        
        Args:
            query: Query string
            vocab_size: Maximum vocabulary size (should match ingestion)
            
        Returns:
            SparseVector for the query
        """
        # Tokenize query
        tokens = query.lower().split()
        
        # Simple approach: use hash-based indexing (consistent with ingestion)
        # In production, use the same vocabulary mapping as ingestion
        indices = []
        values = []
        
        # Create term frequency map
        from collections import Counter
        token_counts = Counter(tokens)
        
        for token, count in token_counts.items():
            # Hash token to vocabulary index (simple approach)
            # In production, use the actual vocabulary from ingestion
            vocab_idx = hash(token) % vocab_size
            # Use normalized term frequency
            tf_score = float(count) / len(tokens) if len(tokens) > 0 else 0.0
            
            if tf_score > 0:
                indices.append(vocab_idx)
                values.append(tf_score)
        
        return SparseVector(indices=indices, values=values)
    
    def hybrid_search(
        self,
        query: str,
        limit: int | None = None,
        filter_dict: Dict[str, Any] | None = None,
        alpha: float | None = None
    ) -> RetrievalResult:
        """Perform hybrid search using both dense and sparse vectors.
        
        Args:
            query: Search query
            limit: Maximum number of results (overrides config.top_k_initial)
            filter_dict: Optional filter conditions
            alpha: Weight for dense search (overrides config.alpha)
            
        Returns:
            RetrievalResult with documents and scores
        """
        start_time = time.time()
        alpha = alpha or self.config.alpha
        limit = limit or self.config.top_k_initial
        
        logger.info(f"🔍 Hybrid search: '{query}' (alpha={alpha}, limit={limit})")
        
        # Generate dense query vector
        dense_query_vector = self.embedder.embed_query_dense(query)
        
        # Generate sparse query vector
        sparse_query_vector = self._generate_sparse_query_vector(query)
        
        # Build Qdrant query with both vectors
        # Qdrant supports hybrid queries with named vectors
        query_dict = {
            "dense": dense_query_vector,
            "sparse": sparse_query_vector
        }
        
        # Build filter if provided
        qdrant_filter = self._build_filter(filter_dict) if filter_dict else None
        
        # Query Qdrant with hybrid search
        # Note: Qdrant's query_points with named vectors automatically combines scores
        # We can also query separately and combine manually for more control
        try:
            # Method 1: Query with both vectors (Qdrant handles combination)
            # This requires Qdrant to support hybrid queries natively
            # For now, we'll query separately and combine manually
            
            # Query with dense vector (using named vector)
            dense_results = self.client.query_points(
                collection_name=self.collection_name,
                query=qdrant_models.NamedVector(
                    name="dense",
                    vector=dense_query_vector
                ),
                limit=limit * 2,  # Get more for combination
                query_filter=qdrant_filter,
                with_payload=True,
                with_vectors=False
            )
            
            # Query with sparse vector (using named sparse vector)
            sparse_results = self.client.query_points(
                collection_name=self.collection_name,
                query=qdrant_models.NamedSparseVector(
                    name="sparse",
                    vector=sparse_query_vector
                ),
                limit=limit * 2,  # Get more for combination
                query_filter=qdrant_filter,
                with_payload=True,
                with_vectors=False
            )
            
            # Combine results
            combined_results = self._combine_hybrid_scores(
                dense_results.points if hasattr(dense_results, 'points') else list(dense_results),
                sparse_results.points if hasattr(sparse_results, 'points') else list(sparse_results),
                alpha=alpha
            )
            
        except Exception as e:
            logger.warning(f"Hybrid query failed, falling back to dense-only: {e}")
            # Fallback to dense-only search
            dense_results = self.client.query_points(
                collection_name=self.collection_name,
                query=dense_query_vector,
                limit=limit,
                query_filter=qdrant_filter,
                with_payload=True,
                with_vectors=False
            )
            
            points = dense_results.points if hasattr(dense_results, 'points') else list(dense_results)
            combined_results = [
                {
                    "point": point,
                    "score": point.score if hasattr(point, 'score') else 0.0,
                    "dense_score": point.score if hasattr(point, 'score') else 0.0,
                    "sparse_score": 0.0
                }
                for point in points
            ]
        
        # Sort by combined score
        combined_results.sort(key=lambda x: x["score"], reverse=True)
        
        # Filter by threshold and limit
        filtered_results = [
            r for r in combined_results
            if r["score"] >= self.config.score_threshold
        ][:limit]
        
        # Convert to DocumentScore objects
        document_scores = []
        for result in filtered_results:
            point = result["point"]
            payload = point.payload if hasattr(point, 'payload') else {}
            
            doc = Document(
                page_content=payload.get("text", payload.get("page_content", "")),
                metadata=payload.get("metadata", {}) if isinstance(payload.get("metadata"), dict) else {}
            )
            
            document_scores.append(DocumentScore(
                document=doc,
                score=float(result["score"]),
                metadata={
                    "dense_score": float(result.get("dense_score", 0.0)),
                    "sparse_score": float(result.get("sparse_score", 0.0)),
                    "point_id": str(point.id) if hasattr(point, 'id') else None
                },
                retrieval_method="hybrid"
            ))
        
        retrieval_time = time.time() - start_time
        
        logger.info(f"✅ Retrieved {len(document_scores)} documents in {retrieval_time:.3f}s")
        
        return RetrievalResult(
            documents=document_scores,
            query=query,
            total_results=len(document_scores),
            retrieval_time=retrieval_time
        )
    
    def _combine_hybrid_scores(
        self,
        dense_points: List[Any],
        sparse_points: List[Any],
        alpha: float
    ) -> List[Dict[str, Any]]:
        """Combine dense and sparse search scores.
        
        Args:
            dense_points: Results from dense vector search
            sparse_points: Results from sparse vector search
            alpha: Weight for dense scores (1-alpha for sparse)
            
        Returns:
            List of combined results with scores
        """
        # Create maps of point_id -> score
        dense_scores: Dict[str, float] = {}
        sparse_scores: Dict[str, float] = {}
        all_points: Dict[str, Any] = {}
        
        # Process dense results
        for point in dense_points:
            point_id = str(point.id) if hasattr(point, 'id') else str(point)
            score = point.score if hasattr(point, 'score') else 0.0
            # Normalize cosine similarity to [0, 1]
            normalized_score = (score + 1) / 2 if score < 0 else score
            dense_scores[point_id] = normalized_score
            all_points[point_id] = point
        
        # Process sparse results
        for point in sparse_points:
            point_id = str(point.id) if hasattr(point, 'id') else str(point)
            score = point.score if hasattr(point, 'score') else 0.0
            # Sparse scores are typically already positive
            sparse_scores[point_id] = max(0.0, float(score))
            if point_id not in all_points:
                all_points[point_id] = point
        
        # Normalize scores to [0, 1] range
        max_dense = max(dense_scores.values()) if dense_scores else 1.0
        max_sparse = max(sparse_scores.values()) if sparse_scores else 1.0
        
        # Combine scores
        combined = []
        all_point_ids = set(dense_scores.keys()) | set(sparse_scores.keys())
        
        for point_id in all_point_ids:
            dense_score = dense_scores.get(point_id, 0.0)
            sparse_score = sparse_scores.get(point_id, 0.0)
            
            # Normalize
            dense_norm = (dense_score / max_dense) if max_dense > 0 else 0.0
            sparse_norm = (sparse_score / max_sparse) if max_sparse > 0 else 0.0
            
            # Combine with alpha weighting
            combined_score = alpha * dense_norm + (1 - alpha) * sparse_norm
            
            combined.append({
                "point": all_points[point_id],
                "score": combined_score,
                "dense_score": dense_norm,
                "sparse_score": sparse_norm
            })
        
        return combined
    
    def rerank_documents(
        self,
        query: str,
        docs: List[Document],
        top_k: int | None = None
    ) -> List[DocumentScore]:
        """Rerank documents using cross-encoder.
        
        Args:
            query: Search query
            docs: List of documents to rerank
            top_k: Number of top results to return (overrides config.top_k_final)
            
        Returns:
            List of reranked DocumentScore objects
        """
        if not self.reranker:
            raise ValueError("Reranking is not enabled. Set use_reranking=True in config.")
        
        if not docs:
            return []
        
        logger.info(f"🔄 Reranking {len(docs)} documents...")
        
        # Use reranker
        reranked = self.reranker.rerank(
            query=query,
            documents=docs,
            original_scores=None
        )
        
        # Apply top_k if specified
        if top_k is not None:
            reranked = reranked[:top_k]
        
        logger.info(f"✅ Reranked to {len(reranked)} documents")
        
        return reranked
    
    def search_and_rerank(
        self,
        query: str,
        limit: int | None = None,
        filter_dict: Dict[str, Any] | None = None,
        alpha: float | None = None
    ) -> RetrievalResult:
        """Perform hybrid search followed by reranking.
        
        Args:
            query: Search query
            limit: Maximum number of final results (overrides config.top_k_final)
            filter_dict: Optional filter conditions
            alpha: Weight for dense search (overrides config.alpha)
            
        Returns:
            RetrievalResult with reranked documents
        """
        # Step 1: Hybrid search
        initial_result = self.hybrid_search(
            query=query,
            limit=self.config.top_k_initial,  # Get more for reranking
            filter_dict=filter_dict,
            alpha=alpha
        )
        
        if not initial_result.documents:
            return initial_result
        
        # Step 2: Rerank if enabled
        if self.config.use_reranking and self.reranker:
            documents = [ds.document for ds in initial_result.documents]
            reranked_docs = self.rerank_documents(
                query=query,
                docs=documents,
                top_k=limit or self.config.top_k_final
            )
            
            return RetrievalResult(
                documents=reranked_docs,
                query=query,
                transformed_query=initial_result.transformed_query,
                total_results=len(reranked_docs),
                retrieval_time=initial_result.retrieval_time
            )
        
        # Return initial results (limited if specified)
        if limit and len(initial_result.documents) > limit:
            initial_result.documents = initial_result.documents[:limit]
            initial_result.total_results = len(initial_result.documents)
        
        return initial_result
    
    def _build_filter(self, filter_dict: Dict[str, Any]) -> qdrant_models.Filter | None:
        """Build Qdrant filter from dict."""
        if not filter_dict:
            return None
        
        conditions = []
        for key, value in filter_dict.items():
            if isinstance(value, (str, int, float, bool)):
                conditions.append(
                    qdrant_models.FieldCondition(
                        key=f"metadata.{key}",
                        match=qdrant_models.MatchValue(value=value)
                    )
                )
            elif isinstance(value, list):
                # Handle "in" conditions
                conditions.append(
                    qdrant_models.FieldCondition(
                        key=f"metadata.{key}",
                        match=qdrant_models.MatchAny(any=value)
                    )
                )
        
        if not conditions:
            return None
        
        if len(conditions) == 1:
            return qdrant_models.Filter(must=conditions)
        else:
            return qdrant_models.Filter(must=conditions)
