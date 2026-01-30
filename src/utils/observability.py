"""LangSmith observability setup."""

import os
from typing import Optional
from langchain_core.callbacks import CallbackManager
from langchain_core.tracers import LangChainTracer


def setup_langsmith(
    api_key: Optional[str] = None,
    project_name: str = "deep-research-rag"
) -> None:
    """Setup LangSmith for observability.
    
    Args:
        api_key: LangSmith API key (if None, reads from LANGCHAIN_API_KEY env var)
        project_name: Project name for LangSmith tracking
    """
    api_key = api_key or os.getenv("LANGCHAIN_API_KEY")
    
    if api_key:
        os.environ["LANGCHAIN_TRACING_V2"] = "true"
        os.environ["LANGCHAIN_PROJECT"] = project_name
        os.environ["LANGCHAIN_API_KEY"] = api_key
    else:
        # Disable tracing if no API key
        os.environ["LANGCHAIN_TRACING_V2"] = "false"


def get_callback_manager(project_name: str = "deep-research-rag") -> CallbackManager:
    """Get callback manager with LangSmith tracer.
    
    Args:
        project_name: Project name for LangSmith tracking
        
    Returns:
        CallbackManager instance
    """
    if os.getenv("LANGCHAIN_TRACING_V2") == "true":
        tracer = LangChainTracer(project_name=project_name)
        return CallbackManager([tracer])
    return CallbackManager()
