import streamlit as st
from langchain_core.messages import HumanMessage, AIMessage

# Import app từ file agent.py
# Lưu ý: Đảm bảo file agent.py nằm cùng thư mục src
from agent import app

# --- CẤU HÌNH TRANG ---
st.set_page_config(page_title="Deep Research RAG", page_icon="🕵️‍♂️", layout="wide")

st.title("🕵️‍♂️ Deep Research Assistant")
st.markdown("Hệ thống RAG nâng cao kết hợp **Vector Search (Qdrant)** và **Graph Knowledge (Neo4j)**.")

# --- CSS TÙY CHỈNH (Cho đẹp hơn) ---
st.markdown("""
<style>
    .stChatMessage {
        padding: 1rem;
        border-radius: 10px;
        margin-bottom: 1rem;
    }
</style>
""", unsafe_allow_html=True)

# --- KHỞI TẠO SESSION STATE (Lưu lịch sử chat) ---
if "messages" not in st.session_state:
    st.session_state.messages = []

# --- HIỂN THỊ LỊCH SỬ CHAT ---
for message in st.session_state.messages:
    if isinstance(message, HumanMessage):
        with st.chat_message("user"):
            st.markdown(message.content)
    elif isinstance(message, AIMessage):
        with st.chat_message("assistant"):
            st.markdown(message.content)

# --- XỬ LÝ INPUT NGƯỜI DÙNG ---
user_input = st.chat_input("Nhập câu hỏi nghiên cứu của bạn...")

if user_input:
    # 1. Hiển thị câu hỏi người dùng
    st.session_state.messages.append(HumanMessage(content=user_input))
    with st.chat_message("user"):
        st.markdown(user_input)

    # 2. Xử lý của Agent
    with st.chat_message("assistant"):
        # Tạo container để hiển thị trạng thái suy nghĩ
        status_container = st.status("🤖 Agent đang suy nghĩ...", expanded=True)
        
        try:
            inputs = {"messages": st.session_state.messages}
            final_response = ""
            
            # Stream các bước chạy của LangGraph
            for output in app.stream(inputs):
                for node_name, node_content in output.items():
                    # Hiển thị log dựa trên Node đang chạy
                    if node_name == "agent":
                        status_container.write("🧠 **Agent:** Đang phân tích và ra quyết định...")
                    elif node_name == "tools":
                        # Lấy thông tin tool vừa chạy (nếu có)
                        last_message = node_content["messages"][-1]
                        status_container.write(f"🛠️ **Tool:** Đã thu thập dữ liệu xong.")
                        status_container.write(last_message)
                        # (Optional) Bạn có thể in chi tiết data tool trả về tại đây nếu muốn debug
            
            # Lấy kết quả cuối cùng từ state
            # Chúng ta cần invoke lại lần cuối hoặc lấy từ output của loop trước đó
            # Cách an toàn nhất là lấy message cuối cùng từ output stream
            final_response = app.invoke(inputs)["messages"][-1].content
            
            status_container.update(label="✅ Hoàn thành!", state="complete", expanded=False)
            
            # Hiển thị câu trả lời cuối cùng
            st.markdown(final_response)
            
            # Lưu vào lịch sử
            st.session_state.messages.append(AIMessage(content=final_response))
            
        except Exception as e:
            status_container.update(label="❌ Có lỗi xảy ra", state="error")
            st.error(f"Error: {e}")

# --- SIDEBAR (Thông tin phụ) ---
with st.sidebar:
    st.header("Graph Knowledge Status")
    try:
        from neo4j import GraphDatabase
        import os
        # Quick check Neo4j count
        driver = GraphDatabase.driver(os.getenv("NEO4J_URI"), auth=(os.getenv("NEO4J_USERNAME"), os.getenv("NEO4J_PASSWORD")))
        with driver.session() as session:
            count = session.run("MATCH (n) RETURN count(n) as c").single()["c"]
        st.metric("Tổng số Node (Graph)", count)
        driver.close()
    except:
        st.warning("Không kết nối được Neo4j")
    
    st.info("💡 **Mẹo:** Hỏi về quan hệ giữa các bài báo để thấy sức mạnh của Graph RAG.")