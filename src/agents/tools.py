"""Agent tools for research."""

from typing import Any
from langchain_core.tools import tool


class ResearchTools:
    """Collection of research tools for agents."""
    
    def __init__(self, retriever: Any, graph_db: Any | None = None, web_search: Any | None = None):
        """Initialize research tools.
        
        Args:
            retriever: HybridRetriever instance
            graph_db: Optional graph database client (e.g., Neo4j)
            web_search: Optional web search client (e.g., Tavily)
        """
        self.retriever = retriever
        self.graph_db = graph_db
        self.web_search = web_search
    
    def get_tools(self) -> list:
        """Get list of LangChain tools."""
        tools = [self.search_documents]
        
        if self.graph_db:
            tools.append(self.explore_relationships)
        
        if self.web_search:
            tools.append(self.search_internet)
        
        return tools
    
    @tool
    def search_documents(self, query: str) -> str:
        """Search documents in vector database using hybrid search.
        
        Use this tool when you need to find detailed information, definitions,
        methodologies, or technical content from the document collection.
        
        Args:
            query: Search query string
            
        Returns:
            Retrieved document content
        """
        result = self.retriever.search(query)
        
        if not result.documents:
            return "No relevant documents found in the database."
        
        # Format results
        formatted_results = []
        for i, doc_score in enumerate(result.documents, 1):
            formatted_results.append(
                f"[{i}] Score: {doc_score.score:.3f}\n"
                f"Content: {doc_score.document.page_content[:500]}...\n"
                f"Metadata: {doc_score.document.metadata}"
            )
        
        return "\n\n---\n\n".join(formatted_results)
    
    @tool
    def explore_relationships(self, entity_name: str) -> str:
        """Explore entity relationships in graph database.
        
        Use this tool when you need to find relationships between authors, papers,
        or other entities in the knowledge graph.
        
        Args:
            entity_name: Name of entity to explore
            
        Returns:
            Relationship information
        """
        if not self.graph_db:
            return "Graph database not configured."
        
        # This is a placeholder - implement based on your graph DB
        return f"Graph search for '{entity_name}' not yet implemented."
    
    @tool
    def search_internet(self, query: str) -> str:
        """Search the internet for latest information.
        
        Use this tool when the database doesn't have recent information,
        or when you need to find current events, latest research, or updates.
        
        Args:
            query: Search query string
            
        Returns:
            Web search results
        """
        if not self.web_search:
            return "Web search not configured."
        
        # This is a placeholder - implement based on your web search provider
        return f"Web search for '{query}' not yet implemented."
