"""
Demo 9: 多 Agent 协作系统（项目最终形态）
目标：把前面所有模块整合成一个完整系统

架构：
  用户提问
      ↓
  [路由 Agent]  判断问题类型
     ↙    ↓    ↘
[知识库]  [记忆]  [通用]   三个专门的子 Agent
     ↘    ↓    ↙
    [记忆模块]  自动保存重要信息
      ↓
    最终回答

对应简历亮点：
  多 Agent 协作架构 / 意图识别 / 任务拆解 / 记忆管理 / RAG 知识库
"""
import os
import json
import datetime
import chromadb
from openai import OpenAI
from langgraph.graph import StateGraph, END
from typing import TypedDict, Annotated
from langgraph.graph.message import add_messages
from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage, AIMessage

# ── 初始化 ────────────────────────────────────────────────
os.environ["OPENAI_API_KEY"] = os.environ.get("DEEPSEEK_API_KEY", "")
os.environ["OPENAI_BASE_URL"] = "https://api.deepseek.com"

llm_raw = OpenAI(
    api_key=os.environ.get("DEEPSEEK_API_KEY"),
    base_url="https://api.deepseek.com"
)
llm = ChatOpenAI(model="deepseek-chat")

chroma_client = chromadb.PersistentClient(path="./chroma_db")

# 知识库（Demo 6 建好的）
try:
    kb_collection = chroma_client.get_collection("company_docs")
except:
    kb_collection = None

# 记忆库（Demo 8 建好的）
try:
    mem_collection = chroma_client.get_collection("user_memory")
except:
    mem_collection = chroma_client.create_collection("user_memory")


# ── State ────────────────────────────────────────────────
class State(TypedDict):
    messages: Annotated[list, add_messages]
    route: str          # 路由决策：kb / memory / general
    user_input: str     # 原始用户输入


# ── 工具函数 ─────────────────────────────────────────────
def search_kb(query: str) -> str:
    if not kb_collection:
        return "知识库未初始化，请先运行 Demo 6"
    results = kb_collection.query(query_texts=[query], n_results=2)
    if not results["ids"][0]:
        return "知识库中未找到相关信息"
    return "\n\n".join([
        f"【{results['metadatas'][0][i]['topic']}】{results['documents'][0][i]}"
        for i in range(len(results["ids"][0]))
    ])


def save_memory(content: str) -> str:
    mem_id = f"mem_{datetime.datetime.now().strftime('%Y%m%d%H%M%S%f')}"
    mem_collection.add(
        ids=[mem_id],
        documents=[content],
        metadatas={"created_at": datetime.datetime.now().isoformat()}
    )
    return f"已记住：{content}"


def get_memories(query: str) -> str:
    count = mem_collection.count()
    if count == 0:
        return "暂无记忆"
    results = mem_collection.query(
        query_texts=[query],
        n_results=min(3, count)
    )
    if not results["ids"][0]:
        return "未找到相关记忆"
    return "\n".join([
        f"[{results['metadatas'][0][i]['created_at'][:10]}] {results['documents'][0][i]}"
        for i in range(len(results["ids"][0]))
    ])


# ── 节点1：路由 Agent（意图识别）────────────────────────
def router_node(state: State) -> dict:
    """判断问题类型，决定由哪个子 Agent 处理"""
    user_input = state["user_input"]

    response = llm_raw.chat.completions.create(
        model="deepseek-chat",
        messages=[
            {
                "role": "system",
                "content": (
                    "你是一个路由器，判断用户问题的类型，只返回以下三个词之一：\n"
                    "- kb：问题涉及公司内部政策、规范、报销、假期、部署流程等\n"
                    "- memory：用户在提供个人信息，或询问之前说过的内容\n"
                    "- general：其他普通问题\n"
                    "只返回一个词，不要解释。"
                )
            },
            {"role": "user", "content": user_input}
        ]
    )

    route = response.choices[0].message.content.strip().lower()
    if route not in ("kb", "memory", "general"):
        route = "general"

    print(f"  [路由] {user_input[:20]}... → {route}")
    return {"route": route}


# ── 节点2：知识库 Agent ───────────────────────────────────
def kb_agent_node(state: State) -> dict:
    """专门处理公司知识库相关问题"""
    user_input = state["user_input"]
    kb_result = search_kb(user_input)

    response = llm_raw.chat.completions.create(
        model="deepseek-chat",
        messages=[
            {
                "role": "system",
                "content": (
                    "你是公司内部助手，只根据以下文档内容回答，不要编造。\n\n"
                    f"【相关文档】\n{kb_result}"
                )
            },
            {"role": "user", "content": user_input}
        ]
    )

    answer = response.choices[0].message.content
    return {"messages": [AIMessage(content=f"[知识库] {answer}")]}


# ── 节点3：记忆 Agent ─────────────────────────────────────
def memory_agent_node(state: State) -> dict:
    """处理记忆存取：保存用户信息 或 回忆历史"""
    user_input = state["user_input"]
    existing = get_memories(user_input)

    response = llm_raw.chat.completions.create(
        model="deepseek-chat",
        messages=[
            {
                "role": "system",
                "content": (
                    "你负责管理用户记忆。\n"
                    f"【已有记忆】\n{existing}\n\n"
                    "如果用户在提供新信息，提取核心内容并以'保存记忆:'开头返回。\n"
                    "如果用户在询问记忆中的信息，直接根据已有记忆回答。"
                )
            },
            {"role": "user", "content": user_input}
        ]
    )

    answer = response.choices[0].message.content

    # 如果需要保存记忆
    if answer.startswith("保存记忆:"):
        content = answer.replace("保存记忆:", "").strip()
        save_memory(content)
        answer = f"好的，我已经记住了：{content}"

    return {"messages": [AIMessage(content=f"[记忆] {answer}")]}


# ── 节点4：通用 Agent ─────────────────────────────────────
def general_agent_node(state: State) -> dict:
    """处理普通问题，同时注入历史记忆做个性化回答"""
    user_input = state["user_input"]
    memories = get_memories(user_input)

    system = "你是一个通用助手，回答简洁，用中文。"
    if memories not in ("暂无记忆", "未找到相关记忆"):
        system += f"\n\n【关于用户你知道】\n{memories}"

    response = llm_raw.chat.completions.create(
        model="deepseek-chat",
        messages=[
            {"role": "system", "content": system},
            {"role": "user", "content": user_input}
        ]
    )

    answer = response.choices[0].message.content
    return {"messages": [AIMessage(content=answer)]}


# ── 条件边：根据路由决定去哪个子 Agent ───────────────────
def route_decision(state: State) -> str:
    return state.get("route", "general")


# ── 构建图 ────────────────────────────────────────────────
def build_graph():
    graph = StateGraph(State)

    graph.add_node("router", router_node)
    graph.add_node("kb_agent", kb_agent_node)
    graph.add_node("memory_agent", memory_agent_node)
    graph.add_node("general_agent", general_agent_node)

    graph.set_entry_point("router")

    graph.add_conditional_edges(
        "router",
        route_decision,
        {
            "kb":      "kb_agent",
            "memory":  "memory_agent",
            "general": "general_agent"
        }
    )

    graph.add_edge("kb_agent",      END)
    graph.add_edge("memory_agent",  END)
    graph.add_edge("general_agent", END)

    return graph.compile()


# ── 主程序 ────────────────────────────────────────────────
def run():
    app = build_graph()

    print("多 Agent 系统启动（输入 'quit' 退出）")
    print("架构：路由 → [知识库 Agent / 记忆 Agent / 通用 Agent]")
    print("=" * 50)

    while True:
        user_input = input("\n你: ").strip()
        if user_input.lower() == "quit":
            break
        if not user_input:
            continue

        result = app.invoke({
            "messages": [HumanMessage(content=user_input)],
            "route": "",
            "user_input": user_input
        })

        final_answer = result["messages"][-1].content
        print(f"\nAgent: {final_answer}")


if __name__ == "__main__":
    run()
