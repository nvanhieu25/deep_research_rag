"""Example usage of the ingestion pipeline."""

from qdrant_client import QdrantClient
from qdrant_client.http import exceptions

from .pipeline import IngestionPipeline, PipelineConfig
from ..utils.config import get_settings


def main():
    """Example: Ingest documents using the pipeline."""
    # Get settings
    settings = get_settings()
    
    # Initialize Qdrant client
    try:
        qdrant_client = QdrantClient(
            url=settings.qdrant_url,
            api_key=settings.qdrant_api_key
        )
    except Exception as e:
        print(f"Error connecting to Qdrant: {e}")
        print("Make sure Qdrant is running at", settings.qdrant_url)
        return
    
    # Configure pipeline
    config = PipelineConfig(
        dense_model="text-embedding-3-large",
        use_semantic_chunking=True,
        use_sparse=True,
        collection_name=settings.qdrant_collection,
        recreate_collection=False  # Set to True to recreate collection
    )
    
    # Initialize pipeline
    pipeline = IngestionPipeline(qdrant_client, config)
    
    # Example 1: Ingest a single PDF file
    print("=" * 60)
    print("Example 1: Ingest a single PDF file")
    print("=" * 60)
    try:
        result = pipeline.ingest_file("path/to/your/document.pdf")
        print(f"✅ Successfully ingested: {result}")
    except FileNotFoundError:
        print("⚠️  File not found. Please update the path.")
    except Exception as e:
        print(f"❌ Error: {e}")
    
    # Example 2: Ingest all PDFs from a directory
    print("\n" + "=" * 60)
    print("Example 2: Ingest all PDFs from a directory")
    print("=" * 60)
    try:
        result = pipeline.ingest_directory(
            "path/to/documents/",
            file_extensions=['.pdf', '.txt']
        )
        print(f"✅ Successfully ingested {result['successful']} files")
        print(f"❌ Failed: {result['failed']} files")
    except FileNotFoundError:
        print("⚠️  Directory not found. Please update the path.")
    except Exception as e:
        print(f"❌ Error: {e}")
    
    # Example 3: Ingest papers from Arxiv
    print("\n" + "=" * 60)
    print("Example 3: Ingest papers from Arxiv")
    print("=" * 60)
    try:
        result = pipeline.ingest_arxiv(
            query="Retrieval Augmented Generation",
            max_docs=3
        )
        print(f"✅ Successfully ingested: {result}")
    except Exception as e:
        print(f"❌ Error: {e}")
    
    # Get collection info
    print("\n" + "=" * 60)
    print("Collection Information")
    print("=" * 60)
    vector_store = pipeline.get_vector_store()
    info = vector_store.collection_info()
    print(f"Collection: {info['name']}")
    print(f"Points count: {info['points_count']}")
    print(f"Vectors config: {info['vectors']}")


if __name__ == "__main__":
    main()
