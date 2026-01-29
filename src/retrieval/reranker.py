"""Cross-encoder reranking."""

from typing import List
import time
from pydantic import BaseModel, Field
from langchain_core.documents import Document

from .models import DocumentScore, RetrievalResult

# Try to import reranking libraries
try:
    from sentence_transformers import CrossEncoder
    HAS_SENTENCE_TRANSFORMERS = True
except ImportError:
    HAS_SENTENCE_TRANSFORMERS = False

try:
    from flashrank import Ranker
    HAS_FLASHRANK = True
except ImportError:
    HAS_FLASHRANK = False


class RerankerConfig(BaseModel):
    """Configuration for reranking."""
    model_name: str = Field(
        default="cross-encoder/ms-marco-MiniLM-L-6-v2",
        description="Cross-encoder model name"
    )
    reranker_type: str = Field(
        default="sentence_transformers",
        description="Reranker type: 'sentence_transformers' or 'flashrank'"
    )
    top_k: int = Field(default=5, ge=1, le=20, description="Number of top results after reranking")
    batch_size: int = Field(default=32, description="Batch size for reranking")


class CrossEncoderReranker:
    """Cross-encoder reranker for retrieval results."""
    
    def __init__(self, config: RerankerConfig):
        self.config = config
        self.model = None
        self.ranker_type = config.reranker_type.lower()
        
        if self.ranker_type == "flashrank" and HAS_FLASHRANK:
            self.model = Ranker(model_name=config.model_name)
        elif self.ranker_type == "sentence_transformers" and HAS_SENTENCE_TRANSFORMERS:
            self.model = CrossEncoder(config.model_name)
        else:
            if self.ranker_type == "flashrank":
                raise ImportError("FlashRank not installed. Install with: pip install flashrank")
            elif self.ranker_type == "sentence_transformers":
                raise ImportError("sentence-transformers not installed. Install with: pip install sentence-transformers")
            else:
                raise ValueError(f"Unknown reranker type: {self.ranker_type}")
    
    def rerank(
        self,
        query: str,
        documents: List[Document],
        original_scores: List[float] | None = None
    ) -> List[DocumentScore]:
        """Rerank documents using cross-encoder."""
        if not documents:
            return []
        
        start_time = time.time()
        
        # Prepare pairs based on reranker type
        if self.ranker_type == "flashrank":
            # FlashRank expects list of dicts
            passages = [
                {"id": str(i), "text": doc.page_content, "meta": doc.metadata}
                for i, doc in enumerate(documents)
            ]
            # FlashRank rerank
            reranked_items = self.model.rank(query, passages, top_k=len(passages))
            
            # Create mapping of id -> (doc, score)
            reranked_map = {}
            for item in reranked_items:
                idx = int(item.get("id", 0))
                score = float(item.get("score", 0.0))
                reranked_map[idx] = (documents[idx], score)
            
            # Create reranked list in order
            reranked = []
            for idx in range(len(documents)):
                if idx in reranked_map:
                    doc, rerank_score = reranked_map[idx]
                    original_score = original_scores[idx] if original_scores and idx < len(original_scores) else 0.0
                    reranked.append(DocumentScore(
                        document=doc,
                        score=float(rerank_score),
                        metadata={
                            "original_score": float(original_score),
                            "rerank_score": float(rerank_score),
                            "reranked": True
                        },
                        retrieval_method="reranked"
                    ))
        else:
            # Sentence Transformers expects list of [query, doc] pairs
            pairs = [[query, doc.page_content] for doc in documents]
            
            # Get scores in batches
            scores = []
            for i in range(0, len(pairs), self.config.batch_size):
                batch = pairs[i:i + self.config.batch_size]
                batch_scores = self.model.predict(batch)
                scores.extend(batch_scores.tolist() if hasattr(batch_scores, 'tolist') else list(batch_scores))
            
            # Normalize scores to [0, 1] if needed
            min_score = min(scores) if scores else 0
            max_score = max(scores) if scores else 1
            if max_score > min_score:
                normalized_scores = [(s - min_score) / (max_score - min_score) for s in scores]
            else:
                normalized_scores = scores
            
            # Sort by score
            scored_docs = list(zip(documents, normalized_scores, original_scores or [0.0] * len(documents)))
            scored_docs.sort(key=lambda x: x[1], reverse=True)
            
            # Return top-k as DocumentScore objects
            reranked = []
            for doc, rerank_score, original_score in scored_docs[:self.config.top_k]:
                reranked.append(DocumentScore(
                    document=doc,
                    score=float(rerank_score),
                    metadata={
                        "original_score": float(original_score),
                        "rerank_score": float(rerank_score),
                        "reranked": True
                    },
                    retrieval_method="reranked"
                ))
        
        return reranked
    
    def rerank_from_result(
        self,
        query: str,
        retrieval_result: RetrievalResult
    ) -> RetrievalResult:
        """Rerank a RetrievalResult and return updated result."""
        documents = [ds.document for ds in retrieval_result.documents]
        original_scores = [ds.score for ds in retrieval_result.documents]
        
        reranked_docs = self.rerank(query, documents, original_scores)
        
        return RetrievalResult(
            documents=reranked_docs,
            query=retrieval_result.query,
            transformed_query=retrieval_result.transformed_query,
            total_results=len(reranked_docs),
            retrieval_time=retrieval_result.retrieval_time
        )
