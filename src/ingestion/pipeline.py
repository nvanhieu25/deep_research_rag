"""Complete data ingestion pipeline for Deep Research RAG."""

from typing import List, Dict, Any, Optional
from pathlib import Path
import logging
from collections import Counter
from pydantic import BaseModel, Field

from langchain_core.documents import Document
from langchain_openai import OpenAIEmbeddings
from qdrant_client import QdrantClient

from .loaders import DocumentLoader, LoaderConfig
from .chunkers import DocumentChunker, ChunkingConfig
from .embedders import HybridEmbedder, EmbeddingConfig
from .vector_store import HybridVectorStore, VectorStoreConfig

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class PipelineConfig(BaseModel):
    """Configuration for the ingestion pipeline."""
    # Document loading
    use_unstructured: bool = Field(default=True, description="Use UnstructuredLoader for PDFs")
    
    # Chunking
    chunk_size: int = Field(default=1000, ge=100, le=2000)
    chunk_overlap: int = Field(default=200, ge=0, le=500)
    use_semantic_chunking: bool = Field(default=True)
    semantic_threshold: float = Field(default=0.5, ge=0.0, le=1.0)
    
    # Embeddings
    dense_model: str = Field(default="text-embedding-3-large", description="OpenAI embedding model")
    use_sparse: bool = Field(default=True, description="Use sparse embeddings (BM25)")
    
    # Qdrant
    collection_name: str = Field(default="research_docs")
    recreate_collection: bool = Field(default=False)
    
    # Processing
    batch_size: int = Field(default=50, description="Batch size for embeddings and upsert")


class IngestionPipeline:
    """Complete ingestion pipeline: Load -> Chunk -> Embed -> Store."""
    
    def __init__(
        self,
        qdrant_client: QdrantClient,
        config: PipelineConfig | None = None
    ):
        """Initialize ingestion pipeline.
        
        Args:
            qdrant_client: Qdrant client instance
            config: Pipeline configuration
        """
        self.config = config or PipelineConfig()
        self.qdrant_client = qdrant_client
        
        # Initialize components
        self.loader = DocumentLoader(
            LoaderConfig(use_unstructured=self.config.use_unstructured)
        )
        
        self.chunker = DocumentChunker(
            ChunkingConfig(
                chunk_size=self.config.chunk_size,
                chunk_overlap=self.config.chunk_overlap,
                use_semantic=self.config.use_semantic_chunking,
                semantic_threshold=self.config.semantic_threshold,
                embedding_model=self.config.dense_model
            )
        )
        
        self.embedder = HybridEmbedder(
            EmbeddingConfig(
                dense_model=self.config.dense_model,
                dense_dim=self._get_embedding_dim(),
                use_sparse=self.config.use_sparse
            )
        )
        
        self.vector_store = HybridVectorStore(
            qdrant_client,
            VectorStoreConfig(
                collection_name=self.config.collection_name,
                dense_vector_size=self._get_embedding_dim(),
                recreate_collection=self.config.recreate_collection
            )
        )
    
    def _get_embedding_dim(self) -> int:
        """Get embedding dimension based on model."""
        model_dims = {
            "text-embedding-3-small": 1536,
            "text-embedding-3-large": 3072,
            "text-embedding-ada-002": 1536,
        }
        return model_dims.get(self.config.dense_model, 1536)
    
    def _extract_metadata(
        self,
        document: Document,
        source_path: Path | None = None
    ) -> Dict[str, Any]:
        """Extract rich metadata from document.
        
        Args:
            document: LangChain document
            source_path: Path to source file
            
        Returns:
            Metadata dictionary with source, page, author, type, etc.
        """
        metadata = document.metadata.copy() if document.metadata else {}
        
        # Extract source filename
        if source_path:
            metadata["source"] = str(source_path.name)
            metadata["source_path"] = str(source_path)
        elif "source" in metadata:
            source_path = Path(metadata["source"])
            metadata["source"] = source_path.name
        
        # Extract page number
        if "page" not in metadata:
            # Try to extract from metadata
            if "page_number" in metadata:
                metadata["page"] = metadata["page_number"]
            else:
                metadata["page"] = metadata.get("page", 0)
        
        # Extract author (if available in metadata)
        if "author" not in metadata:
            metadata["author"] = metadata.get("authors", metadata.get("Author", "Unknown"))
        
        # Determine content type (text, table, figure, etc.)
        if "type" not in metadata:
            # Simple heuristic: check if content looks like a table
            content = document.page_content
            if "\t" in content or "|" in content or content.count("\n") > content.count(" ") * 0.5:
                metadata["type"] = "table"
            else:
                metadata["type"] = "text"
        
        return metadata
    
    def ingest_file(
        self,
        file_path: str | Path,
        file_type: str | None = None
    ) -> Dict[str, Any]:
        """Ingest a single file through the complete pipeline.
        
        Args:
            file_path: Path to file (PDF, DOCX, TXT, etc.)
            file_type: Optional file type override
            
        Returns:
            Dictionary with ingestion statistics
        """
        file_path = Path(file_path)
        logger.info(f"📥 Loading file: {file_path}")
        
        # Step 1: Load documents
        documents = self.loader.load(file_path, file_type)
        logger.info(f"✅ Loaded {len(documents)} document(s)")
        
        if not documents:
            raise ValueError(f"No documents loaded from {file_path}")
        
        # Step 2: Chunk documents
        logger.info("✂️  Chunking documents...")
        chunks = self.chunker.chunk_documents(documents)
        logger.info(f"✅ Created {len(chunks)} chunks")
        
        # Step 3: Extract texts and metadata
        texts = [chunk.page_content for chunk in chunks]
        all_metadata = [
            self._extract_metadata(chunk, file_path) 
            for chunk in chunks
        ]
        
        # Step 4: Generate dense embeddings
        logger.info("🧠 Generating dense embeddings...")
        dense_embeddings = self.embedder.embed_dense(texts)
        logger.info(f"✅ Generated {len(dense_embeddings)} dense embeddings")
        
        # Step 5: Fit BM25 and generate sparse vectors
        sparse_vectors: List[Dict[int, float]] = []
        if self.config.use_sparse:
            logger.info("🔍 Fitting BM25 and generating sparse vectors...")
            self.embedder.fit_bm25(texts)
            
            # Generate sparse vectors using term frequencies
            # Create a vocabulary from all documents
            all_tokens = []
            for text in texts:
                tokens = text.lower().split()
                all_tokens.extend(tokens)
            
            vocab = {token: idx for idx, token in enumerate(sorted(set(all_tokens)))}
            
            # Generate sparse vectors for each document using term frequencies
            for text in texts:
                tokens = text.lower().split()
                token_counts = Counter(tokens)
                
                # Create sparse vector: {vocab_index: tf_score}
                sparse_vec = {}
                for token, count in token_counts.items():
                    if token in vocab:
                        vocab_idx = vocab[token]
                        # Use term frequency (can be normalized or raw count)
                        tf_score = float(count) / len(tokens) if len(tokens) > 0 else 0.0
                        if tf_score > 0:
                            sparse_vec[vocab_idx] = tf_score
                
                sparse_vectors.append(sparse_vec)
            logger.info(f"✅ Generated {len(sparse_vectors)} sparse vectors")
        
        # Step 6: Prepare documents for storage
        logger.info("💾 Preparing documents for storage...")
        documents_to_store = []
        for i, (text, dense_vec, metadata) in enumerate(zip(texts, dense_embeddings, all_metadata)):
            doc_dict = {
                "dense_vector": dense_vec,
                "text": text,
                "metadata": metadata
            }
            
            if sparse_vectors and i < len(sparse_vectors):
                doc_dict["sparse_vector"] = sparse_vectors[i]
            
            documents_to_store.append(doc_dict)
        
        # Step 7: Store in Qdrant
        logger.info(f"📤 Storing {len(documents_to_store)} documents in Qdrant...")
        self.vector_store.upsert_documents(
            documents_to_store,
            batch_size=self.config.batch_size
        )
        logger.info("✅ Ingestion complete!")
        
        return {
            "file": str(file_path),
            "documents_loaded": len(documents),
            "chunks_created": len(chunks),
            "documents_stored": len(documents_to_store),
            "collection": self.config.collection_name
        }
    
    def ingest_directory(
        self,
        directory_path: str | Path,
        file_extensions: List[str] | None = None
    ) -> Dict[str, Any]:
        """Ingest all files from a directory.
        
        Args:
            directory_path: Path to directory
            file_extensions: List of file extensions to process (e.g., ['.pdf', '.txt'])
                            If None, processes all supported formats
            
        Returns:
            Dictionary with ingestion statistics
        """
        directory_path = Path(directory_path)
        if not directory_path.exists():
            raise FileNotFoundError(f"Directory not found: {directory_path}")
        
        if file_extensions is None:
            file_extensions = ['.pdf', '.txt', '.docx', '.doc']
        
        # Find all files
        files = []
        for ext in file_extensions:
            files.extend(directory_path.glob(f"*{ext}"))
            files.extend(directory_path.glob(f"**/*{ext}"))
        
        logger.info(f"📁 Found {len(files)} file(s) to ingest")
        
        results = []
        errors = []
        
        for file_path in files:
            try:
                result = self.ingest_file(file_path)
                results.append(result)
            except Exception as e:
                error_msg = f"Error ingesting {file_path}: {str(e)}"
                logger.error(error_msg)
                errors.append({"file": str(file_path), "error": str(e)})
        
        return {
            "total_files": len(files),
            "successful": len(results),
            "failed": len(errors),
            "results": results,
            "errors": errors
        }
    
    def ingest_arxiv(
        self,
        query: str,
        max_docs: int = 5
    ) -> Dict[str, Any]:
        """Ingest papers from Arxiv.
        
        Args:
            query: Arxiv search query
            max_docs: Maximum number of papers to load
            
        Returns:
            Dictionary with ingestion statistics
        """
        logger.info(f"📥 Loading papers from Arxiv: '{query}'")
        
        # Load documents
        documents = self.loader.load_arxiv(query, max_docs)
        logger.info(f"✅ Loaded {len(documents)} paper(s)")
        
        if not documents:
            raise ValueError(f"No papers found for query: {query}")
        
        # Process each document
        all_chunks = []
        all_texts = []
        all_metadata = []
        
        for doc in documents:
            chunks = self.chunker.chunk_documents([doc])
            all_chunks.extend(chunks)
            
            for chunk in chunks:
                all_texts.append(chunk.page_content)
                all_metadata.append(self._extract_metadata(chunk))
        
        logger.info(f"✂️  Created {len(all_chunks)} chunks")
        
        # Generate embeddings
        logger.info("🧠 Generating dense embeddings...")
        dense_embeddings = self.embedder.embed_dense(all_texts)
        
        sparse_vectors: List[Dict[int, float]] = []
        if self.config.use_sparse:
            logger.info("🔍 Generating sparse vectors...")
            self.embedder.fit_bm25(all_texts)
            
            # Create vocabulary from all texts
            all_tokens = []
            for text in all_texts:
                tokens = text.lower().split()
                all_tokens.extend(tokens)
            
            vocab = {token: idx for idx, token in enumerate(sorted(set(all_tokens)))}
            
            # Generate sparse vectors using term frequencies
            for text in all_texts:
                tokens = text.lower().split()
                token_counts = Counter(tokens)
                
                sparse_vec = {}
                for token, count in token_counts.items():
                    if token in vocab:
                        vocab_idx = vocab[token]
                        tf_score = float(count) / len(tokens) if len(tokens) > 0 else 0.0
                        if tf_score > 0:
                            sparse_vec[vocab_idx] = tf_score
                
                sparse_vectors.append(sparse_vec)
        
        # Prepare and store
        documents_to_store = []
        for i, (text, dense_vec, metadata) in enumerate(zip(all_texts, dense_embeddings, all_metadata)):
            doc_dict = {
                "dense_vector": dense_vec,
                "text": text,
                "metadata": metadata
            }
            if sparse_vectors and i < len(sparse_vectors):
                doc_dict["sparse_vector"] = sparse_vectors[i]
            documents_to_store.append(doc_dict)
        
        logger.info(f"📤 Storing {len(documents_to_store)} documents...")
        self.vector_store.upsert_documents(
            documents_to_store,
            batch_size=self.config.batch_size
        )
        
        logger.info("✅ Arxiv ingestion complete!")
        
        return {
            "query": query,
            "papers_loaded": len(documents),
            "chunks_created": len(all_chunks),
            "documents_stored": len(documents_to_store),
            "collection": self.config.collection_name
        }
    
    def get_vector_store(self) -> HybridVectorStore:
        """Get the vector store instance."""
        return self.vector_store
