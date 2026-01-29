"""LangGraph state definitions."""

from typing import Annotated, TypedDict, List, Dict, Any, Optional
import operator
from langchain_core.messages import BaseMessage
from langchain_core.documents import Document


class AgentState(TypedDict):
    """State for LangGraph workflow."""
    messages: Annotated[List[BaseMessage], operator.add]
    question: str  # User's original question
    documents: List[Document]  # Retrieved documents
    generation: str  # Final generated answer
    is_relevant: bool  # Binary relevance score from grader
    # Additional fields for workflow
    transformed_query: Optional[str]  # HyDE transformed query
    retrieval_result: Optional[Dict[str, Any]]  # Full retrieval result with metadata
