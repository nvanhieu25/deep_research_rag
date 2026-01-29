"""LangGraph orchestration for Deep Research RAG workflow.

This module wires the HyDE transform, retrieval, grading, and generation
nodes into a StateGraph. It provides a builder function that accepts the
required runtime dependencies (retrieval engine and LLM) and returns a
compiled workflow app.

Note: Node classes in `src/agents/nodes.py` require concrete instances of
the retrieval engine and an LLM (ChatOpenAI). To keep construction flexible
across environments (tests, production), we expose `build_lang_graph` which
returns a compiled `app` when called with the appropriate dependencies.
"""

from typing import Any

from langgraph.graph import StateGraph, END

from .state import AgentState
from .nodes import (
    HyDEQueryTransformNode,
    RetrieverNode,
    GraderNode,
    GeneratorNode,
)


def _route_after_grade(state: AgentState) -> str:
    """Conditional edge function for the grader node.

    Returns the next node name based on the boolean `is_relevant` field in
    the state. If any document is relevant (True) -> 'generate', otherwise
    loop back to 'query_transform' to improve the query.
    """
    is_relevant = state.get("is_relevant")
    return "generate" if is_relevant else "query_transform"


def build_lang_graph(retrieval_engine: Any, llm: Any):
    """Build and compile the LangGraph RAG workflow.

    Args:
        retrieval_engine: RetrievalEngine instance used by the retriever node
        llm: ChatOpenAI (or compatible) instance used by HyDE, grader, and generator

    Returns:
        Compiled StateGraph app ready for invocation/streaming
    """
    # Initialize nodes with their runtime dependencies
    transform_node = HyDEQueryTransformNode(llm)
    retrieve_node = RetrieverNode(retrieval_engine)
    grade_node = GraderNode(llm)
    generate_node = GeneratorNode(llm)

    # Create workflow state graph
    workflow = StateGraph(AgentState)

    # Add nodes (use the names requested in the orchestration spec)
    workflow.add_node("query_transform", transform_node)
    workflow.add_node("retrieve", retrieve_node)
    workflow.add_node("grade_documents", grade_node)
    workflow.add_node("generate", generate_node)

    # Entry point
    workflow.set_entry_point("query_transform")

    # Linear edges
    workflow.add_edge("query_transform", "retrieve")
    workflow.add_edge("retrieve", "grade_documents")

    # Conditional routing from grader based on `is_relevant`
    workflow.add_conditional_edges(
        "grade_documents",
        _route_after_grade,
        {
            "generate": "generate",
            "query_transform": "query_transform",
        },
    )

    # Terminal edge
    workflow.add_edge("generate", END)

    # Compile and return app
    return workflow.compile()


# Convenience factory alias. Call `app(retrieval_engine, llm)` to get a compiled
# StateGraph application. We intentionally expose a builder rather than creating
# a global compiled app here because the node classes require runtime
# dependencies (LLM, retrieval engine).
def app(retrieval_engine: Any, llm: Any):
    return build_lang_graph(retrieval_engine, llm)


__all__ = ["build_lang_graph", "app"]
