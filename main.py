"""Entry point for Deep Research RAG CLI.

This script initializes the retrieval engine and LLM, builds the LangGraph
workflow, and provides a small CLI to ask questions or trigger ingestion for
local files.
"""
from __future__ import annotations

import os
import sys
from dotenv import load_dotenv

# Make the `src` package importable when running from the repo root
ROOT = os.path.dirname(__file__)
SRC_PATH = os.path.join(ROOT, "src")
if SRC_PATH not in sys.path:
    sys.path.insert(0, SRC_PATH)

from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage
from langchain_core.documents import Document
from qdrant_client import QdrantClient

from retrieval.engine import RetrievalEngine
from ingestion.embedders import HybridEmbedder, EmbeddingConfig

from agents.graph import build_lang_graph

from ingestion import process_vector_storage, process_graph_storage


load_dotenv()


def init_components():
    """Initialize LLM, Qdrant client, embedder, and retrieval engine."""
    # LLM
    model = os.getenv("OPENAI_MODEL", "gpt-4o")
    llm = ChatOpenAI(model=model, temperature=0)

    # Qdrant
    qdrant_url = os.getenv("QDRANT_URL", "http://localhost:6333")
    collection = os.getenv("QDRANT_COLLECTION_NAME", "arxiv_papers")
    qdrant = QdrantClient(url=qdrant_url)

    # Embedder
    embed_config = EmbeddingConfig()
    embedder = HybridEmbedder(embed_config)

    # Retrieval engine
    engine = RetrievalEngine(
        qdrant_client=qdrant,
        collection_name=collection,
        embedder=embedder,
    )

    return llm, engine


def ingest_file(file_path: str) -> None:
    """Simple helper to ingest a local text/PDF file into the pipeline.

    This creates a single Document from the file contents and runs the
    existing `process_vector_storage` and `process_graph_storage` functions.
    """
    if not os.path.exists(file_path):
        print(f"❌ File not found: {file_path}")
        return

    print(f"📥 Ingesting file: {file_path}")
    try:
        with open(file_path, "r", encoding="utf-8") as f:
            content = f.read()
    except Exception as e:
        print(f"❌ Error reading file: {e}")
        return

    doc = Document(page_content=content, metadata={"source": file_path})
    process_vector_storage([doc])
    process_graph_storage([doc])
    print("✅ Ingestion complete.")


def run_cli():
    llm, engine = init_components()

    print("🔧 Building LangGraph app...")
    app = build_lang_graph(engine, llm)
    print("✅ App ready. Type a question, 'ingest <path>' to ingest a file, or 'exit' to quit.")

    while True:
        try:
            user_input = input("\nYou: ")
            if not user_input:
                continue
            if user_input.lower() in {"exit", "quit"}:
                break

            if user_input.startswith("ingest "):
                _, path = user_input.split(" ", 1)
                ingest_file(path.strip())
                continue

            # Prepare inputs for the workflow
            inputs = {
                "messages": [HumanMessage(content=user_input)],
                "question": user_input,
            }

            print("🤖 Processing... (streaming intermediate steps)")
            # Stream intermediate state updates
            try:
                for output in app.stream(inputs):
                    # Print high level progress keys
                    printed = ", ".join(output.keys())
                    print(f"  → Nodes finished: {printed}")
            except Exception:
                # Streaming may not be implemented for all backends; ignore
                pass

            # Invoke to get final result
            result = app.invoke(inputs)
            generation = result.get("generation") or result.get("messages")

            if isinstance(generation, list):
                # If messages returned, get last message content
                try:
                    print("\n🤖 Answer:\n", generation[-1].content)
                except Exception:
                    print("\n🤖 Answer:\n", generation)
            else:
                print("\n🤖 Answer:\n", generation)

        except KeyboardInterrupt:
            print("\nExiting...")
            break
        except Exception as e:
            print(f"❌ Error while processing: {e}")


if __name__ == "__main__":
    run_cli()
