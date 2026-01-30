"""Qdrant storage for embeddings."""

from typing import List, Dict, Any, Optional
import uuid
from pydantic import BaseModel, Field
from qdrant_client import QdrantClient
from qdrant_client.http import models


class StorageConfig(BaseModel):
    """Configuration for storage."""
    collection_name: str
    vector_size: int = Field(default=1536, description="Dimension of dense vectors")
    distance: str = Field(default="Cosine", description="Distance metric: Cosine, Euclidean, Dot")
    recreate_collection: bool = Field(default=False, description="Recreate collection if exists")


class QdrantStorage:
    """Qdrant storage handler."""
    
    def __init__(self, client: QdrantClient, config: StorageConfig):
        self.client = client
        self.config = config
        self._ensure_collection()
    
    def _ensure_collection(self) -> None:
        """Ensure collection exists with proper configuration."""
        collection_exists = self.client.collection_exists(self.config.collection_name)
        
        if collection_exists and self.config.recreate_collection:
            self.client.delete_collection(self.config.collection_name)
            collection_exists = False
        
        if not collection_exists:
            distance_map = {
                "Cosine": models.Distance.COSINE,
                "Euclidean": models.Distance.EUCLID,
                "Dot": models.Distance.DOT,
            }
            
            self.client.create_collection(
                collection_name=self.config.collection_name,
                vectors_config=models.VectorParams(
                    size=self.config.vector_size,
                    distance=distance_map.get(self.config.distance, models.Distance.COSINE)
                )
            )
    
    def store(
        self,
        documents: List[Dict[str, Any]],
        batch_size: int = 50
    ) -> None:
        """Store documents in Qdrant.
        
        Args:
            documents: List of dicts with keys:
                - 'vector': List[float] - dense embedding
                - 'text': str - document text
                - 'metadata': Dict[str, Any] - document metadata
                - 'id': Optional[str] - document ID (auto-generated if not provided)
            batch_size: Number of documents to process per batch
        """
        points = []
        
        for doc in documents:
            doc_id = doc.get("id", str(uuid.uuid4()))
            vector = doc.get("vector")
            text = doc.get("text", "")
            metadata = doc.get("metadata", {})
            
            if vector is None:
                raise ValueError(f"Document {doc_id} missing 'vector' field")
            
            points.append(models.PointStruct(
                id=doc_id,
                vector=vector,
                payload={
                    "text": text,
                    "metadata": metadata
                }
            ))
        
        # Batch upsert
        for i in range(0, len(points), batch_size):
            batch = points[i:i + batch_size]
            self.client.upsert(
                collection_name=self.config.collection_name,
                points=batch
            )
    
    def delete_collection(self) -> None:
        """Delete the collection."""
        if self.client.collection_exists(self.config.collection_name):
            self.client.delete_collection(self.config.collection_name)
    
    def collection_info(self) -> Dict[str, Any]:
        """Get collection information."""
        info = self.client.get_collection(self.config.collection_name)
        return {
            "name": info.name,
            "vectors_count": info.points_count,
            "config": {
                "vector_size": info.config.params.vectors.size,
                "distance": info.config.params.vectors.distance,
            }
        }
