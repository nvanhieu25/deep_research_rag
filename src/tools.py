import os
from typing import List, Dict, Any
from dotenv import load_dotenv

from langchain_openai import OpenAIEmbeddings
from langchain_community.vectorstores import Qdrant
from qdrant_client import QdrantClient
from neo4j import GraphDatabase
from tavily import TavilyClient

# Load config
load_dotenv()

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
QDRANT_URL = os.getenv("QDRANT_URL", "http://localhost:6333")
QDRANT_COLLECTION = os.getenv("QDRANT_COLLECTION_NAME", "arxiv_papers")
NEO4J_URI = os.getenv("NEO4J_URI", "bolt://localhost:7687")
NEO4J_USER = os.getenv("NEO4J_USERNAME", "neo4j")
NEO4J_PASSWORD = os.getenv("NEO4J_PASSWORD", "password123")
TAVILY_API_KEY = os.getenv("TAVILY_API_KEY")

# --- TOOL 1: VECTOR SEARCH (Qdrant) ---
def get_vector_retriever():
    """Khởi tạo Retriever kết nối với Qdrant."""
    embeddings = OpenAIEmbeddings(model="text-embedding-3-small")
    
    # Kết nối Client
    client = QdrantClient(url=QDRANT_URL)

    # Backwards-compat: some versions of LangChain expect the qdrant
    # client to expose a `search` method. Newer qdrant-client uses
    # `query_points`/`query_batch_points`. Attach a `search` shim to the
    # client instance so its type remains `qdrant_client.QdrantClient`.
    def _qdrant_search_shim(
        collection_name,
        query_vector=None,
        query_filter=None,
        search_params=None,
        limit=10,
        offset=None,
        with_payload=True,
        with_vectors=False,
        score_threshold=None,
        consistency=None,
        **kwargs,
    ):
        # Call the modern API and normalize the response into a list of
        # objects with `payload`, `score`, and `id` attributes, which older
        # langchain integrations expect.
        raw = client.query_points(
            collection_name=collection_name,
            query=query_vector,
            query_filter=query_filter,
            search_params=search_params,
            limit=limit,
            offset=offset,
            with_payload=with_payload,
            with_vectors=with_vectors,
            score_threshold=score_threshold,
            consistency=consistency,
            **kwargs,
        )

        # If we got a QueryResponse with native ScoredPoint objects, return them directly
        if hasattr(raw, "points"):
            return raw.points

        # Normalize different possible return formats
        from types import SimpleNamespace
        import uuid

        results = raw
        if hasattr(raw, "result"):
            results = raw.result

        try:
            iterator = iter(results)
        except TypeError:
            return []

        normalized = []
        for item in results:
            # If already a scored-point-like object with id, keep it
            if hasattr(item, "payload") and hasattr(item, "score") and hasattr(item, "id"):
                normalized.append(item)
                continue

            # dict-like
            if isinstance(item, dict):
                payload = item.get("payload") or {}
                score = item.get("score") or item.get("distance") or None
                _id = item.get("id") or (payload.get("id") if isinstance(payload, dict) else None)
                if _id is None:
                    _id = str(uuid.uuid4())
                normalized.append(SimpleNamespace(payload=payload, score=score, id=_id))
                continue

            # tuple/list guesses
            if isinstance(item, (list, tuple)):
                # (payload, score)
                if len(item) >= 2 and isinstance(item[1], (int, float)):
                    payload = item[0] or {}
                    score = float(item[1])
                    _id = payload.get("id") if isinstance(payload, dict) else None
                    if _id is None:
                        _id = str(uuid.uuid4())
                    normalized.append(SimpleNamespace(payload=payload, score=score, id=_id))
                    continue
                # (id, payload)
                if len(item) >= 2 and isinstance(item[1], dict):
                    payload = item[1]
                    score = None
                    _id = payload.get("id") if isinstance(payload, dict) else None
                    if _id is None:
                        _id = str(uuid.uuid4())
                    normalized.append(SimpleNamespace(payload=payload, score=score, id=_id))
                    continue

            # Fallback
            normalized.append(SimpleNamespace(payload={}, score=None, id=str(uuid.uuid4())))

        return normalized

    setattr(client, "search", _qdrant_search_shim)
    
    # Tạo đối tượng VectorStore của LangChain
    vector_store = Qdrant(
        client=client,
        collection_name=QDRANT_COLLECTION,
        embeddings=embeddings,
    )
    return vector_store.as_retriever(search_kwargs={"k": 3})

def query_vector_db(query: str) -> str:
    """Tool để Agent tìm kiếm nội dung chi tiết trong bài báo."""
    print(f"🔍 [Vector Search] Đang tìm: '{query}'")
    retriever = get_vector_retriever()
    docs = retriever.invoke(query)
    
    if not docs:
        return "Không tìm thấy thông tin liên quan trong cơ sở dữ liệu vector."
    
    # Ghép nội dung các chunk tìm được thành 1 đoạn văn
    result = "\n---\n".join([f"Source: {d.metadata.get('Title', 'Unknown')}\nContent: {d.page_content}" for d in docs])
    return result

# --- TOOL 2: GRAPH SEARCH (Neo4j) ---
def query_graph_db(entity_name: str) -> str:
    """Tool để tìm mối quan hệ của một Tác giả hoặc Bài báo."""
    print(f"🕸️  [Graph Search] Đang tìm quan hệ của: '{entity_name}'")
    
    driver = GraphDatabase.driver(NEO4J_URI, auth=(NEO4J_USER, NEO4J_PASSWORD))
    
    query = """
    MATCH (n)-[r]-(m)
    WHERE n.title CONTAINS $name OR n.name CONTAINS $name
    RETURN labels(n) as Type_A, n.title as Title_A, n.name as Name_A, type(r) as Relation, labels(m) as Type_B, m.title as Title_B, m.name as Name_B
    LIMIT 10
    """
    
    results_text = []
    with driver.session() as session:
        result = session.run(query, name=entity_name)
        for record in result:
            # Xử lý logic hiển thị cho đẹp
            node_a = record["Title_A"] if record["Title_A"] else record["Name_A"]
            node_b = record["Title_B"] if record["Title_B"] else record["Name_B"]
            relation = record["Relation"]
            results_text.append(f"{node_a} --[{relation}]--> {node_b}")
            
    driver.close()
    
    if not results_text:
        return f"Không tìm thấy mối quan hệ nào trong Graph cho '{entity_name}'."
        
    return "\n".join(results_text)

# --- TOOL 3: WEB SEARCH (Tavily) ---
def query_web_tavily(query: str) -> str:
    """Tool để tìm kiếm thông tin mới nhất trên Internet."""
    print(f"🌐 [Web Search] Đang tìm online: '{query}'")
    
    if not TAVILY_API_KEY:
        return "Lỗi: Chưa cấu hình TAVILY_API_KEY."
        
    tavily = TavilyClient(api_key=TAVILY_API_KEY)
    response = tavily.search(query=query, search_depth="basic", max_results=3)
    
    context = []
    for result in response.get("results", []):
        context.append(f"Title: {result['title']}\nUrl: {result['url']}\nContent: {result['content']}")
        
    return "\n---\n".join(context)

# --- TEST AREA ---
if __name__ == "__main__":
    # Test thử các tool
    print("--- TESTING TOOLS ---")
    
    # 1. Test Vector
    print("\n1. Test Vector Search:")
    print(query_vector_db("RAG limitation"))
    
    # 2. Test Graph (Thay tên tác giả bằng tên thật bạn thấy trong Neo4j Browser)
    print("\n2. Test Graph Search:")
    # Lấy thử một tên tác giả phổ biến nếu data RAG có, ví dụ "Patrick Lewis" (tác giả RAG gốc)
    # Hoặc search từ khóa chung
    print(query_graph_db("Retrieval")) 
    
    # 3. Test Web
    print("\n3. Test Web Search:")
    print(query_web_tavily("LangGraph latest version features"))