"""LangGraph nodes for Deep Research RAG workflow."""

from typing import Dict, Any, List
import logging
from pydantic import BaseModel, Field
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.documents import Document

from .state import AgentState
from ..retrieval.engine import RetrievalEngine

logger = logging.getLogger(__name__)


# ============================================================================
# Pydantic Models for Structured Outputs
# ============================================================================

class RelevanceGrade(BaseModel):
    """Binary relevance grade for a document."""
    is_relevant: bool = Field(description="Whether the document is relevant to the query (yes/no)")
    reasoning: str = Field(description="Brief explanation for the relevance decision")


# ============================================================================
# Node Implementations
# ============================================================================

class HyDEQueryTransformNode:
    """Query Transform node using HyDE (Hypothetical Document Embeddings).
    
    HyDE generates a hypothetical answer to the query, which is then used
    for retrieval. This improves alignment between query and document embeddings.
    """
    
    def __init__(self, llm: ChatOpenAI):
        """Initialize HyDE node.
        
        Args:
            llm: ChatOpenAI instance for generating hypothetical answers
        """
        self.llm = llm
        self.prompt = ChatPromptTemplate.from_messages([
            ("system", """You are a helpful assistant that generates hypothetical answers to questions.
Your task is to write a detailed, informative answer to the given question as if you were explaining
it to someone. This hypothetical answer will be used to improve document retrieval.
Write a comprehensive answer that covers the key points and concepts related to the question."""),
            ("human", """Question: {question}

Generate a detailed hypothetical answer to this question. Write as if you are explaining
the answer comprehensively, including key concepts, definitions, and relevant details.

Hypothetical Answer:""")
        ])
    
    def __call__(self, state: AgentState) -> Dict[str, Any]:
        """Transform query using HyDE.
        
        Args:
            state: Current agent state
            
        Returns:
            Updated state with transformed_query (hypothetical answer)
        """
        question = state.get("question", "")
        
        if not question:
            logger.warning("No question found in state")
            return {**state, "transformed_query": ""}
        
        logger.info(f"🔄 Transforming query with HyDE: '{question[:50]}...'")
        
        try:
            chain = self.prompt | self.llm
            response = chain.invoke({"question": question})
            hypothetical_answer = response.content.strip()
            
            logger.info(f"✅ Generated hypothetical answer ({len(hypothetical_answer)} chars)")
            
            return {
                **state,
                "transformed_query": hypothetical_answer
            }
        except Exception as e:
            logger.error(f"Error in HyDE transformation: {e}")
            # Fallback to original question
            return {
                **state,
                "transformed_query": question
            }


class RetrieverNode:
    """Retriever node that uses RetrievalEngine for hybrid search and reranking."""
    
    def __init__(self, retrieval_engine: RetrievalEngine):
        """Initialize retriever node.
        
        Args:
            retrieval_engine: RetrievalEngine instance for document retrieval
        """
        self.retrieval_engine = retrieval_engine
    
    def __call__(self, state: AgentState) -> Dict[str, Any]:
        """Retrieve and rerank documents.
        
        Args:
            state: Current agent state
            
        Returns:
            Updated state with documents and retrieval_result
        """
        # Use transformed query (HyDE answer) if available, otherwise use original question
        query = state.get("transformed_query") or state.get("question", "")
        
        if not query:
            logger.warning("No query found in state")
            return {
                **state,
                "documents": [],
                "retrieval_result": None
            }
        
        logger.info(f"🔍 Retrieving documents for query: '{query[:50]}...'")
        
        try:
            # Perform hybrid search with reranking
            result = self.retrieval_engine.search_and_rerank(
                query=query,
                limit=self.retrieval_engine.config.top_k_final
            )
            
            # Extract documents
            documents = [doc_score.document for doc_score in result.documents]
            
            # Store retrieval metadata
            retrieval_metadata = {
                "query": result.query,
                "total_results": result.total_results,
                "retrieval_time": result.retrieval_time,
                "document_scores": [
                    {
                        "score": doc_score.score,
                        "metadata": doc_score.metadata,
                        "retrieval_method": doc_score.retrieval_method
                    }
                    for doc_score in result.documents
                ]
            }
            
            logger.info(f"✅ Retrieved {len(documents)} documents")
            
            return {
                **state,
                "documents": documents,
                "retrieval_result": retrieval_metadata
            }
        except Exception as e:
            logger.error(f"Error in retrieval: {e}")
            return {
                **state,
                "documents": [],
                "retrieval_result": {"error": str(e)}
            }


class GraderNode:
    """Grader node that evaluates document relevance using LLM with structured output."""
    
    def __init__(self, llm: ChatOpenAI):
        """Initialize grader node.
        
        Args:
            llm: ChatOpenAI instance with structured output support
        """
        # Try to use structured output, fallback to regular LLM if not available
        try:
            self.llm = llm.with_structured_output(RelevanceGrade)
            self.use_structured_output = True
        except (AttributeError, TypeError):
            # Fallback for older LangChain versions
            self.llm = llm
            self.use_structured_output = False
            logger.warning("Structured output not available, using JSON parsing fallback")
        self.prompt = ChatPromptTemplate.from_messages([
            ("system", """You are a document relevance evaluator. Your task is to determine
if a retrieved document is relevant to answering the user's question.

A document is relevant if:
- It contains information that directly answers the question
- It provides context or background information needed to understand the answer
- It discusses concepts, methods, or facts mentioned in the question

A document is NOT relevant if:
- It is completely unrelated to the question
- It only mentions the topic in passing without substantive information
- It contradicts the question's premise without addressing it

Return a binary decision (yes/no) with brief reasoning."""),
            ("human", """Question: {question}

Document:
{document}

Is this document relevant to answering the question? Return your evaluation as JSON with
'is_relevant' (boolean) and 'reasoning' (string) fields.""")
        ])
    
    def __call__(self, state: AgentState) -> Dict[str, Any]:
        """Grade documents for relevance.
        
        Args:
            state: Current agent state
            
        Returns:
            Updated state with is_relevant flag (True if any document is relevant)
        """
        question = state.get("question", "")
        documents = state.get("documents", [])
        
        if not documents:
            logger.warning("No documents to grade")
            return {
                **state,
                "is_relevant": False
            }
        
        logger.info(f"📊 Grading {len(documents)} documents for relevance...")
        
        relevant_count = 0
        graded_documents = []
        
        for i, doc in enumerate(documents):
            try:
                # Format document for grading
                doc_text = doc.page_content[:1000]  # Limit length for efficiency
                doc_metadata = doc.metadata or {}
                
                # Create grading prompt
                chain = self.prompt | self.llm
                response = chain.invoke({
                    "question": question,
                    "document": doc_text
                })
                
                # Parse response
                if self.use_structured_output:
                    grade = response
                    is_relevant = grade.is_relevant
                    reasoning = grade.reasoning
                else:
                    # Parse JSON from response
                    import json
                    content = response.content.strip()
                    # Remove markdown code blocks if present
                    if content.startswith("```"):
                        content = content.split("```")[1]
                        if content.startswith("json"):
                            content = content[4:]
                    content = content.strip()
                    
                    try:
                        grade_dict = json.loads(content)
                        is_relevant = bool(grade_dict.get("is_relevant", False))
                        reasoning = grade_dict.get("reasoning", "No reasoning provided")
                    except json.JSONDecodeError:
                        # Fallback: try to infer from text
                        is_relevant = "yes" in content.lower() or "true" in content.lower()
                        reasoning = content
                
                if is_relevant:
                    relevant_count += 1
                
                # Store grade in document metadata
                doc.metadata = {
                    **doc_metadata,
                    "is_relevant": is_relevant,
                    "relevance_reasoning": reasoning
                }
                
                graded_documents.append(doc)
                
                logger.debug(f"Document {i+1}: {'✅ Relevant' if is_relevant else '❌ Not relevant'}")
                
            except Exception as e:
                logger.error(f"Error grading document {i+1}: {e}")
                # Default to not relevant on error
                doc.metadata = {
                    **(doc.metadata or {}),
                    "is_relevant": False,
                    "relevance_reasoning": f"Error during grading: {str(e)}"
                }
                graded_documents.append(doc)
        
        # Overall relevance: True if at least one document is relevant
        is_relevant = relevant_count > 0
        
        logger.info(f"✅ Grading complete: {relevant_count}/{len(documents)} documents relevant")
        
        return {
            **state,
            "documents": graded_documents,
            "is_relevant": is_relevant
        }


class GeneratorNode:
    """Generator node that synthesizes the final answer with strict source citation."""
    
    def __init__(self, llm: ChatOpenAI):
        """Initialize generator node.
        
        Args:
            llm: ChatOpenAI instance for answer generation
        """
        self.llm = llm
        self.prompt = ChatPromptTemplate.from_messages([
            ("system", """You are a research assistant that provides accurate, well-sourced answers.

CRITICAL CITATION REQUIREMENTS:
- You MUST cite sources for every claim, fact, or piece of information
- Use the format: [Source: filename.pdf, page X] or [Source: filename.pdf, page X-Y]
- If page number is not available, use: [Source: filename.pdf]
- If source name is not available, use: [Source: Document N]
- Cite sources immediately after the relevant information
- Multiple citations can be combined: [Source: file1.pdf, page 2] [Source: file2.pdf, page 5]

Answer Guidelines:
- Use only the information provided in the context
- If the context doesn't contain enough information, clearly state this
- Be precise and factual
- Organize your answer logically
- Include all relevant details from the sources"""),
            ("human", """Question: {question}

Context Documents:
{context}

Generate a comprehensive answer to the question, citing sources for every claim using the format:
[Source: filename.pdf, page X]

Answer:""")
        ])
    
    def _format_context_with_sources(self, documents: List[Document]) -> str:
        """Format documents with source information for context.
        
        Args:
            documents: List of Document objects with metadata
            
        Returns:
            Formatted context string with source citations
        """
        context_parts = []
        
        for i, doc in enumerate(documents):
            metadata = doc.metadata or {}
            
            # Extract source information
            source = metadata.get("source", metadata.get("source_path", f"Document {i+1}"))
            page = metadata.get("page", metadata.get("page_number"))
            
            # Format source string
            if page is not None:
                source_str = f"[Source: {source}, page {page}]"
            else:
                source_str = f"[Source: {source}]"
            
            # Format document content with source
            content = doc.page_content.strip()
            context_parts.append(f"{source_str}\n{content}")
        
        return "\n\n---\n\n".join(context_parts)
    
    def __call__(self, state: AgentState) -> Dict[str, Any]:
        """Generate final answer with source citations.
        
        Args:
            state: Current agent state
            
        Returns:
            Updated state with generation (final answer)
        """
        from langchain_core.messages import HumanMessage, AIMessage
        
        question = state.get("question", "")
        documents = state.get("documents", [])
        
        # Filter to only relevant documents if available
        relevant_docs = [
            doc for doc in documents
            if doc.metadata.get("is_relevant", True)  # Default to True if not graded
        ]
        
        if not relevant_docs:
            relevant_docs = documents  # Use all if none marked as relevant
        
        if not relevant_docs:
            generation = "I couldn't find any relevant documents to answer your question."
            logger.warning("No documents available for generation")
        else:
            logger.info(f"📝 Generating answer from {len(relevant_docs)} documents...")
            
            # Format context with source information
            context = self._format_context_with_sources(relevant_docs)
            
            try:
                chain = self.prompt | self.llm
                response = chain.invoke({
                    "question": question,
                    "context": context
                })
                generation = response.content.strip()
                
                logger.info(f"✅ Generated answer ({len(generation)} chars)")
            except Exception as e:
                logger.error(f"Error in generation: {e}")
                generation = f"Error generating answer: {str(e)}"
        
        # Update messages
        messages = state.get("messages", [])
        messages.append(AIMessage(content=generation))
        
        return {
            **state,
            "generation": generation,
            "messages": messages
        }
