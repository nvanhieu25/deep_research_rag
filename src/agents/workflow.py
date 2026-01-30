"""LangGraph workflow builder."""

from typing import Any
from langgraph.graph import StateGraph, END
from langchain_openai import ChatOpenAI

from .state import GraphState
from .nodes import QueryTransformNode, RetrieveNode, GradeNode, GenerateNode
from .edges import route_after_grade


def build_research_graph(
    retriever: Any,
    llm: ChatOpenAI,
    grade_threshold: float = 0.7
) -> StateGraph:
    """Build the research RAG graph.
    
    Workflow:
    1. Transform query
    2. Retrieve documents
    3. Grade documents
    4. Generate answer
    
    Args:
        retriever: HybridRetriever instance
        llm: ChatOpenAI instance
        grade_threshold: Minimum relevance score for documents
        
    Returns:
        Compiled LangGraph workflow
    """
    # Initialize nodes
    transform_node = QueryTransformNode(llm)
    retrieve_node = RetrieveNode(retriever)
    grade_node = GradeNode(llm, threshold=grade_threshold)
    generate_node = GenerateNode(llm)
    
    # Build graph
    workflow = StateGraph(GraphState)
    
    # Add nodes
    workflow.add_node("transform", transform_node)
    workflow.add_node("retrieve", retrieve_node)
    workflow.add_node("grade", grade_node)
    workflow.add_node("generate", generate_node)
    
    # Set entry point
    workflow.set_entry_point("transform")
    
    # Add edges
    workflow.add_edge("transform", "retrieve")
    workflow.add_edge("retrieve", "grade")
    workflow.add_conditional_edges(
        "grade",
        route_after_grade,
        {
            "generate": "generate",
            "retrieve": "retrieve"  # Could loop back if needed
        }
    )
    workflow.add_edge("generate", END)
    
    return workflow.compile()
