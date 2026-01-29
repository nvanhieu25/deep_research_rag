"""Prompt templates for agents."""

SYSTEM_PROMPT = """You are a research assistant specialized in deep research tasks.
Use the provided context to answer questions accurately and cite sources when possible.
If the context doesn't contain enough information, say so clearly."""

# HyDE (Hypothetical Document Embeddings) prompt
HYDE_PROMPT = """Generate a detailed hypothetical answer to the following question.
Write as if you are explaining the answer comprehensively, including key concepts,
definitions, and relevant details. This hypothetical answer will be used to improve
document retrieval.

Question: {question}

Hypothetical Answer:"""

# Grader prompt for binary relevance
GRADER_PROMPT = """Evaluate if the following document is relevant to answering the question.

A document is relevant if it contains information that directly answers the question,
provides context needed to understand the answer, or discusses concepts mentioned in the question.

Question: {question}

Document:
{document}

Is this document relevant? Return JSON with 'is_relevant' (boolean) and 'reasoning' (string)."""

# Generator prompt with strict citation requirements
GENERATOR_PROMPT = """Answer the question using the provided context documents.

CRITICAL: You MUST cite sources for every claim using the format:
[Source: filename.pdf, page X]

If page number is unavailable: [Source: filename.pdf]
If source name is unavailable: [Source: Document N]

Question: {question}

Context:
{context}

Answer with citations:"""
