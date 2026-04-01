"""
Demo 5: LangGraph Agent（对比 Demo 3 的手写版本）
目标：用 LangGraph 重写带工具调用的 Agent，感受框架的简洁

Demo 3 手写版：while True + if/elif，自己管理消息列表
LangGraph 版：定义节点和边，框架自动调度循环

核心变化：
  手写循环  →  两个节点（llm_node / tool_node）+ 条件边
  手动追加消息  →  add_messages 自动处理
"""
import os
import json
import datetime
import requests
from typing import TypedDict, Annotated
from langgraph.graph import StateGraph, END
from langgraph.graph.message import add_messages
from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage, ToolMessage, SystemMessage

os.environ["OPENAI_API_KEY"] = os.environ.get("DEEPSEEK_API_KEY", "")
os.environ["OPENAI_BASE_URL"] = "https://api.deepseek.com"


# ── State ────────────────────────────────────────────────
class State(TypedDict):
    messages: Annotated[list, add_messages]


# ── 工具函数（和 Demo 3 一样）────────────────────────────
def get_current_time() -> str:
    return datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")

def calculator(expression: str) -> str:
    try:
        return str(eval(expression))
    except Exception as e:
        return f"计算错误: {e}"

def write_file(filename: str, content: str) -> str:
    try:
        with open(filename, "w", encoding="utf-8") as f:
            f.write(content)
        return f"文件 {filename} 写入成功"
    except Exception as e:
        return f"写入失败: {e}"

def read_file(filename: str) -> str:
    try:
        with open(filename, "r", encoding="utf-8") as f:
            return f.read()
    except FileNotFoundError:
        return f"文件 {filename} 不存在"

def execute_tool(name: str, args: dict) -> str:
    tools_map = {
        "get_current_time": lambda a: get_current_time(),
        "calculator":       lambda a: calculator(a["expression"]),
        "write_file":       lambda a: write_file(a["filename"], a["content"]),
        "read_file":        lambda a: read_file(a["filename"]),
    }
    fn = tools_map.get(name)
    return fn(args) if fn else f"未知工具: {name}"


# ── 工具定义 ─────────────────────────────────────────────
TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "get_current_time",
            "description": "获取当前日期和时间",
            "parameters": {"type": "object", "properties": {}, "required": []}
        }
    },
    {
        "type": "function",
        "function": {
            "name": "calculator",
            "description": "计算数学表达式",
            "parameters": {
                "type": "object",
                "properties": {
                    "expression": {"type": "string", "description": "数学表达式"}
                },
                "required": ["expression"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "write_file",
            "description": "将内容写入本地文件",
            "parameters": {
                "type": "object",
                "properties": {
                    "filename": {"type": "string"},
                    "content": {"type": "string"}
                },
                "required": ["filename", "content"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": "读取本地文件内容",
            "parameters": {
                "type": "object",
                "properties": {
                    "filename": {"type": "string"}
                },
                "required": ["filename"]
            }
        }
    }
]

llm = ChatOpenAI(model="deepseek-chat").bind_tools(TOOLS)


# ── 节点 ─────────────────────────────────────────────────
def llm_node(state: State) -> dict:
    """调用 LLM，可能返回普通回复或工具调用请求"""
    response = llm.invoke(state["messages"])
    return {"messages": [response]}


def tool_node(state: State) -> dict:
    """执行 LLM 请求的所有工具，返回结果"""
    last_message = state["messages"][-1]
    tool_results = []

    for tool_call in last_message.tool_calls:
        name = tool_call["name"]
        args = tool_call["args"]
        print(f"  → 调用工具: {name}({args})")
        result = execute_tool(name, args)
        print(f"  ← 结果: {result}")

        tool_results.append(ToolMessage(
            content=result,
            tool_call_id=tool_call["id"]
        ))

    return {"messages": tool_results}


# ── 条件边：决定继续调工具还是结束 ──────────────────────
def should_continue(state: State) -> str:
    last_message = state["messages"][-1]
    if hasattr(last_message, "tool_calls") and last_message.tool_calls:
        return "tools"   # 有工具调用 → 去 tool_node
    return "end"         # 没有 → 结束


# ── 构建图 ────────────────────────────────────────────────
def build_agent():
    graph = StateGraph(State)

    graph.add_node("llm", llm_node)
    graph.add_node("tools", tool_node)

    graph.set_entry_point("llm")

    # llm 节点之后：有工具调用就去 tools，否则结束
    graph.add_conditional_edges("llm", should_continue, {
        "tools": "tools",
        "end": END
    })

    # tools 执行完后回到 llm（这就是 Agent 循环！）
    graph.add_edge("tools", "llm")

    return graph.compile()


# ── 交互式运行 ────────────────────────────────────────────
def run():
    app = build_agent()

    print("LangGraph Agent 启动（输入 'quit' 退出）")
    print("图结构：tools → llm → tools → ... → END")
    print("=" * 50)

    # 系统提示词放在初始消息里
    messages = [SystemMessage(content="你是一个实用的助手，需要时主动使用工具，回答简洁，中文交流。")]

    while True:
        user_input = input("\n你: ").strip()
        if user_input.lower() == "quit":
            break
        if not user_input:
            continue

        messages.append(HumanMessage(content=user_input))

        # LangGraph 接管循环，自动处理工具调用
        result = app.invoke({"messages": messages})

        # 更新消息历史（保留上下文）
        messages = result["messages"]

        print(f"\nAgent: {messages[-1].content}")


if __name__ == "__main__":
    run()
