"""Configuration management."""

from pydantic_settings import BaseSettings
from pydantic import Field


class Settings(BaseSettings):
    """Application settings."""
    # API Keys
    openai_api_key: str = Field(..., env="OPENAI_API_KEY")
    qdrant_url: str = Field(default="http://localhost:6333", env="QDRANT_URL")
    qdrant_api_key: str | None = Field(default=None, env="QDRANT_API_KEY")
    qdrant_collection: str = Field(default="research_docs", env="QDRANT_COLLECTION_NAME")
    langchain_api_key: str | None = Field(default=None, env="LANGCHAIN_API_KEY")
    
    # Optional: Neo4j Configuration
    neo4j_uri: str | None = Field(default=None, env="NEO4J_URI")
    neo4j_username: str | None = Field(default=None, env="NEO4J_USERNAME")
    neo4j_password: str | None = Field(default=None, env="NEO4J_PASSWORD")
    
    # Optional: Tavily Web Search
    tavily_api_key: str | None = Field(default=None, env="TAVILY_API_KEY")
    
    # Model configs
    embedding_model: str = Field(default="text-embedding-3-small")
    llm_model: str = Field(default="gpt-4o")
    reranker_model: str = Field(default="cross-encoder/ms-marco-MiniLM-L-6-v2")
    
    # Search configs
    hybrid_vector_weight: float = Field(default=0.7)
    hybrid_keyword_weight: float = Field(default=0.3)
    top_k_retrieve: int = Field(default=10)
    top_k_rerank: int = Field(default=5)
    
    # Chunking configs
    chunk_size: int = Field(default=1000)
    chunk_overlap: int = Field(default=200)
    use_semantic_chunking: bool = Field(default=True)
    
    # Grading configs
    grade_threshold: float = Field(default=0.7)
    
    class Config:
        env_file = ".env"
        case_sensitive = False


_settings: Settings | None = None


def get_settings() -> Settings:
    """Get application settings (singleton pattern)."""
    global _settings
    if _settings is None:
        _settings = Settings()
    return _settings
