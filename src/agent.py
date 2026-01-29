import os
import operator
from typing import Annotated, TypedDict, Union, List

from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain_core.messages import SystemMessage, HumanMessage, AIMessage, BaseMessage
from langchain_core.tools import tool

from langgraph.graph import StateGraph, END
from langgraph.prebuilt import ToolNode

# Import các tools chúng ta đã viết ở Phase 2
from tools import query_vector_db, query_graph_db, query_web_tavily

load_dotenv()

# --- 1. ĐỊNH NGHĨA TOOLS CHO AGENT ---
# Chúng ta cần wrap các hàm tools thành định dạng mà LLM hiểu được (OpenAI Function Calling)

@tool
def search_documents(query: str):
    """Tìm kiếm nội dung chi tiết trong cơ sở dữ liệu bài báo khoa học (Vector DB). 
    Sử dụng khi cần tìm kiến thức chuyên sâu, định nghĩa, phương pháp luận."""
    return query_vector_db(query)

@tool
def explore_relationships(entity_name: str):
    """Tìm kiếm mối quan hệ tác giả - bài báo trong đồ thị tri thức (Graph DB).
    Sử dụng khi cần biết ai viết bài này, hoặc tác giả này viết những bài nào."""
    return query_graph_db(entity_name)

@tool
def search_internet(query: str):
    """Tìm kiếm thông tin mới nhất trên internet (Web Search).
    Sử dụng khi Database nội bộ không có thông tin, hoặc cần cập nhật tin tức mới."""
    return query_web_tavily(query)

tools = [search_documents, explore_relationships, search_internet]

# --- 2. KHỞI TẠO LLM VỚI TOOLS ---
llm = ChatOpenAI(model="gpt-4o", temperature=0) # Dùng gpt-4o để function calling chính xác nhất
llm_with_tools = llm.bind_tools(tools)

# --- 3. ĐỊNH NGHĨA STATE (TRẠNG THÁI) ---
# State là bộ nhớ của Agent, lưu trữ toàn bộ lịch sử chat
class AgentState(TypedDict):
    messages: Annotated[List[BaseMessage], operator.add]

# --- 4. XÂY DỰNG CÁC NODE (NÚT XỬ LÝ) ---

def agent_node(state: AgentState):
    """Node suy nghĩ: LLM nhận input và quyết định gọi tool hay trả lời luôn."""
    messages = state["messages"]
    # Gọi LLM
    response = llm_with_tools.invoke(messages)
    return {"messages": [response]}

def should_continue(state: AgentState):
    """Cạnh điều kiện (Conditional Edge): Kiểm tra xem LLM có muốn gọi tool không."""
    last_message = state["messages"][-1]
    
    # Nếu LLM trả về tool_calls -> Chuyển sang node 'tools'
    if last_message.tool_calls:
        return "tools"
    # Nếu không -> Kết thúc (END)
    return END

# --- 5. LẮP RÁP GRAPH (WORKFLOW) ---
workflow = StateGraph(AgentState)

# Thêm Nodes
workflow.add_node("agent", agent_node)
workflow.add_node("tools", ToolNode(tools)) # ToolNode tự động chạy function tương ứng

# Thiết lập điểm bắt đầu
workflow.set_entry_point("agent")

# Thiết lập các cạnh (Edges)
# Từ 'agent' -> kiểm tra điều kiện -> 'tools' hoặc 'END'
workflow.add_conditional_edges(
    "agent",
    should_continue,
    {
        "tools": "tools",
        END: END
    }
)

# Từ 'tools' -> quay lại 'agent' để suy nghĩ tiếp (với kết quả từ tool)
workflow.add_edge("tools", "agent")

# Compile thành App
app = workflow.compile()

# --- 6. CHẠY THỬ (MAIN) ---
if __name__ == "__main__":
    import sys
    
    print("🤖 Agent Deep Research đã sẵn sàng! (Gõ 'exit' để thoát)")
    print("Ví dụ: 'Tìm bài báo về RAG và cho biết ai là tác giả?'")
    
    while True:
        try:
            user_input = input("\nBạn: ")
            if user_input.lower() in ["exit", "quit"]:
                break
            
            # Streaming kết quả để thấy quá trình suy nghĩ
            inputs = {"messages": [HumanMessage(content=user_input)]}
            
            print("🤖 Agent đang suy nghĩ...")
            for output in app.stream(inputs):
                # In ra các bước trung gian (để debug)
                for key, value in output.items():
                    print(f"  --> Node '{key}' vừa chạy xong.")
            
            # Lấy kết quả cuối cùng
            final_response = app.invoke(inputs)["messages"][-1].content
            print(f"\n🤖 Trả lời: {final_response}")
            
        except Exception as e:
            print(f"❌ Lỗi: {e}")