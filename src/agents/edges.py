"""LangGraph conditional edges."""

from typing import Literal
from .state import GraphState


def should_continue(state: GraphState) -> Literal["tools", "end"]:
    """Check if agent should continue with tools or end.
    
    This is used in agent workflows that may need to call tools.
    """
    # Check if last message has tool calls
    messages = state.get("messages", [])
    if messages:
        last_message = messages[-1]
        if hasattr(last_message, 'tool_calls') and last_message.tool_calls:
            return "tools"
    return "end"


def route_after_grade(state: GraphState) -> Literal["generate", "retrieve"]:
    """Route after grading documents.
    
    If no documents passed the grade threshold, we might want to retrieve more.
    Otherwise, proceed to generation.
    """
    graded_docs = state.get("graded_docs", [])
    
    if not graded_docs:
        # No relevant docs, could retrieve more or generate with empty context
        return "generate"  # For now, generate anyway
    
    return "generate"
