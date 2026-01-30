"""Qdrant vector store with hybrid search support (dense + sparse vectors)."""

from typing import List, Dict, Any, Optional
import uuid
from pathlib import Path
from pydantic import BaseModel, Field
from qdrant_client import QdrantClient
from qdrant_client.http import models
from qdrant_client.http.models import (
    Distance,
    VectorParams,
    SparseVectorParams,
    SparseIndices,
    SparseVector,
)


class VectorStoreConfig(BaseModel):
    """Configuration for Qdrant vector store."""
    collection_name: str = Field(..., description="Qdrant collection name")
    dense_vector_size: int = Field(default=3072, description="Dimension of dense vectors (text-embedding-3-large)")
    sparse_vector_size: int = Field(default=10000, description="Max dimension for sparse vectors")
    distance: Distance = Field(default=Distance.COSINE, description="Distance metric for dense vectors")
    recreate_collection: bool = Field(default=False, description="Recreate collection if exists")
    on_disk_payload: bool = Field(default=False, description="Store payload on disk")


class HybridVectorStore:
    """Qdrant vector store with hybrid search (dense + sparse vectors)."""
    
    def __init__(
        self,
        client: QdrantClient,
        config: VectorStoreConfig
    ):
        """Initialize hybrid vector store.
        
        Args:
            client: Qdrant client instance
            config: Vector store configuration
        """
        self.client = client
        self.config = config
        self._ensure_collection()
    
    def _ensure_collection(self) -> None:
        """Ensure collection exists with hybrid search configuration."""
        collection_exists = self.client.collection_exists(self.config.collection_name)
        
        if collection_exists and self.config.recreate_collection:
            self.client.delete_collection(self.config.collection_name)
            collection_exists = False
        
        if not collection_exists:
            # Configure for hybrid search: dense + sparse vectors
            vectors_config = {
                # Dense vector configuration
                "dense": VectorParams(
                    size=self.config.dense_vector_size,
                    distance=self.config.distance,
                    on_disk=False
                ),
                # Sparse vector configuration (for BM25/Splade)
                "sparse": SparseVectorParams(
                    index=models.SparseIndexParams()
                )
            }
            
            self.client.create_collection(
                collection_name=self.config.collection_name,
                vectors_config=vectors_config,
                on_disk_payload=self.config.on_disk_payload
            )
    
    def upsert_documents(
        self,
        documents: List[Dict[str, Any]],
        batch_size: int = 50
    ) -> None:
        """Upsert documents with dense and sparse vectors.
        
        Args:
            documents: List of document dicts with keys:
                - 'dense_vector': List[float] - dense embedding
                - 'sparse_vector': Dict[int, float] | SparseVector - sparse embedding (indices -> values)
                - 'text': str - document text
                - 'metadata': Dict[str, Any] - document metadata (source, page, author, type, etc.)
                - 'id': Optional[str] - document ID (auto-generated if not provided)
            batch_size: Number of documents to process per batch
        """
        points = []
        
        for doc in documents:
            doc_id = doc.get("id", str(uuid.uuid4()))
            dense_vector = doc.get("dense_vector")
            sparse_vector = doc.get("sparse_vector")
            text = doc.get("text", "")
            metadata = doc.get("metadata", {})
            
            if dense_vector is None:
                raise ValueError(f"Document {doc_id} missing 'dense_vector' field")
            
            # Convert sparse vector to Qdrant format if needed
            sparse_vec = None
            if sparse_vector:
                if isinstance(sparse_vector, dict):
                    # Convert dict {index: value} to SparseVector
                    indices = list(sparse_vector.keys())
                    values = list(sparse_vector.values())
                    sparse_vec = SparseVector(
                        indices=indices,
                        values=values
                    )
                elif isinstance(sparse_vector, SparseVector):
                    sparse_vec = sparse_vector
            
            # Build vectors dict for hybrid search
            vectors: Dict[str, Any] = {
                "dense": dense_vector
            }
            if sparse_vec:
                vectors["sparse"] = sparse_vec
            
            # Build payload with rich metadata
            payload = {
                "text": text,
                **metadata  # Include all metadata fields (source, page, author, type, etc.)
            }
            
            points.append(models.PointStruct(
                id=doc_id,
                vector=vectors,
                payload=payload
            ))
        
        # Batch upsert
        for i in range(0, len(points), batch_size):
            batch = points[i:i + batch_size]
            self.client.upsert(
                collection_name=self.config.collection_name,
                points=batch
            )
    
    def upsert_single(
        self,
        dense_vector: List[float],
        text: str,
        metadata: Dict[str, Any],
        sparse_vector: Dict[int, float] | SparseVector | None = None,
        doc_id: str | None = None
    ) -> str:
        """Upsert a single document.
        
        Returns:
            Document ID
        """
        if doc_id is None:
            doc_id = str(uuid.uuid4())
        
        doc_dict = {
            "id": doc_id,
            "dense_vector": dense_vector,
            "text": text,
            "metadata": metadata
        }
        
        if sparse_vector:
            doc_dict["sparse_vector"] = sparse_vector
        
        self.upsert_documents([doc_dict], batch_size=1)
        return doc_id
    
    def delete_collection(self) -> None:
        """Delete the collection."""
        if self.client.collection_exists(self.config.collection_name):
            self.client.delete_collection(self.config.collection_name)
    
    def collection_info(self) -> Dict[str, Any]:
        """Get collection information."""
        info = self.client.get_collection(self.config.collection_name)
        
        vectors_info = {}
        if hasattr(info.config.params, 'vectors'):
            vectors_config = info.config.params.vectors
            if isinstance(vectors_config, dict):
                if "dense" in vectors_config:
                    dense_config = vectors_config["dense"]
                    vectors_info["dense"] = {
                        "size": dense_config.size,
                        "distance": dense_config.distance
                    }
                if "sparse" in vectors_config:
                    vectors_info["sparse"] = {"enabled": True}
        
        return {
            "name": info.name,
            "points_count": info.points_count,
            "vectors": vectors_info,
            "config": {
                "on_disk_payload": info.config.params.on_disk_payload
            }
        }
    
    def get_client(self) -> QdrantClient:
        """Get the Qdrant client."""
        return self.client
    
    def collection_exists(self) -> bool:
        """Check if collection exists."""
        return self.client.collection_exists(self.config.collection_name)
