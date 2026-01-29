import os
import uuid
from typing import List

from dotenv import load_dotenv
from langchain_community.document_loaders import ArxivLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings
from langchain_core.documents import Document

from qdrant_client import QdrantClient
from qdrant_client.http import models
from neo4j import GraphDatabase

# 1. Load biến môi trường
load_dotenv()

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
QDRANT_URL = os.getenv("QDRANT_URL", "http://localhost:6333")
QDRANT_COLLECTION = os.getenv("QDRANT_COLLECTION_NAME", "arxiv_papers")
NEO4J_URI = os.getenv("NEO4J_URI", "bolt://localhost:7687")
NEO4J_USER = os.getenv("NEO4J_USERNAME", "neo4j")
NEO4J_PASSWORD = os.getenv("NEO4J_PASSWORD", "password123")

# 2. Khởi tạo Clients
# Qdrant
qdrant_client = QdrantClient(url=QDRANT_URL)

# Neo4j
neo4j_driver = GraphDatabase.driver(NEO4J_URI, auth=(NEO4J_USER, NEO4J_PASSWORD))

# OpenAI Embedding
embeddings_model = OpenAIEmbeddings(model="text-embedding-3-small")

def load_arxiv_papers(query: str, max_docs: int = 5) -> List[Document]:
    """Tải bài báo từ Arxiv."""
    print(f"📥 Đang tải {max_docs} bài báo về '{query}' từ Arxiv...")
    loader = ArxivLoader(
        query=query,
        load_max_docs=max_docs,
        doc_content_chars_max=None # Lấy full text
    )
    # Use summaries to avoid downloading PDFs (which requires PyMuPDF/fitz)
    docs = loader.get_summaries_as_docs()
    print(f"✅ Đã tải xong {len(docs)} tài liệu.")
    return docs

def process_vector_storage(docs: List[Document]):
    """Chia nhỏ văn bản, embed và lưu vào Qdrant."""
    print("🧠 Bắt đầu xử lý Vector (Qdrant)...")
    
    # 1. Chunking (Cắt nhỏ văn bản)
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200
    )
    splits = text_splitter.split_documents(docs)
    print(f"✂️  Đã chia thành {len(splits)} chunks.")

    # 2. Tạo Collection nếu chưa có
    if not qdrant_client.collection_exists(QDRANT_COLLECTION):
        qdrant_client.create_collection(
            collection_name=QDRANT_COLLECTION,
            vectors_config=models.VectorParams(
                size=1536, # Kích thước của text-embedding-3-small
                distance=models.Distance.COSINE
            )
        )
        print(f"🆕 Đã tạo collection mới: {QDRANT_COLLECTION}")

    # 3. Embedding & Upsert
    points = []
    print("⏳ Đang tạo embedding (có thể mất chút thời gian)...")
    
    # Batch processing để tránh lỗi
    batch_size = 50
    for i in range(0, len(splits), batch_size):
        batch = splits[i:i+batch_size]
        texts = [d.page_content for d in batch]
        metadatas = [d.metadata for d in batch]
        
        # Gọi OpenAI API
        vectors = embeddings_model.embed_documents(texts)
        
        for j, vector in enumerate(vectors):
            doc_id = str(uuid.uuid4())
            points.append(models.PointStruct(
                id=doc_id,
                vector=vector,
                payload={
                    "page_content": texts[j],
                    "metadata": metadatas[j]
                }
            ))
            
    # Đẩy vào Qdrant
    qdrant_client.upsert(
        collection_name=QDRANT_COLLECTION,
        points=points
    )
    print(f"✅ Đã lưu {len(points)} vectors vào Qdrant.")

def process_graph_storage(docs: List[Document]):
    """Trích xuất thông tin Tác giả - Bài báo và lưu vào Neo4j."""
    print("🕸️  Bắt đầu xử lý Graph (Neo4j)...")
    
    with neo4j_driver.session() as session:
        for doc in docs:
            meta = doc.metadata
            
            # ArxivLoader trả về Title, Summary, Authors, Published
            title = meta.get("Title", "Unknown Title")
            arxiv_id = meta.get("Entry ID", str(uuid.uuid4()))
            summary = meta.get("Summary", "")
            published = meta.get("Published", "")
            authors = meta.get("Authors", "").split(", ") # Giả định authors ngăn cách bởi dấu phẩy
            
            # Cypher Query để tạo Node Paper
            create_paper_query = """
            MERGE (p:Paper {id: $id})
            SET p.title = $title, 
                p.summary = $summary, 
                p.published = $published
            """
            session.run(create_paper_query, id=arxiv_id, title=title, summary=summary, published=published)
            
            # Tạo Node Author và quan hệ WROTE
            for author_name in authors:
                author_name = author_name.strip()
                if not author_name: continue
                
                create_author_relation_query = """
                MATCH (p:Paper {id: $id})
                MERGE (a:Author {name: $name})
                MERGE (a)-[:WROTE]->(p)
                """
                session.run(create_author_relation_query, id=arxiv_id, name=author_name)
                
    print(f"✅ Đã xây dựng xong Graph cho {len(docs)} bài báo.")

def main():
    # Bước 1: Tải dữ liệu
    # Thử tìm kiếm về "Graph RAG" hoặc "Retrieval Augmented Generation"
    search_query = "Retrieval Augmented Generation"
    docs = load_arxiv_papers(search_query, max_docs=3) # Test với 3 bài trước
    
    if not docs:
        print("❌ Không tìm thấy bài báo nào.")
        return

    # Bước 2: Lưu vào Vector DB (Qdrant)
    process_vector_storage(docs)

    # Bước 3: Lưu vào Graph DB (Neo4j)
    process_graph_storage(docs)
    
    print("\n🎉 HOÀN THÀNH PHASE 1! Dữ liệu đã sẵn sàng.")
    neo4j_driver.close()

if __name__ == "__main__":
    main()