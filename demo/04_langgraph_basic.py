"""
Demo 4: LangGraph 基础概念
目标：理解 State / Node / Edge / Graph 四个核心概念

对比 Demo 3 的手写循环：
  手写：while True + if/elif 控制流程
  LangGraph：定义节点和边，框架自动调度
"""
import os
from typing import TypedDict, Annotated
from langgraph.graph import StateGraph, END
from langgraph.graph.message import add_messages
from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage, AIMessage

# ── 第一步：定义 State（节点间传递的数据结构）────────────
# State 就像 C++ 里的 struct，每个节点读取并更新它
class State(TypedDict):
    messages: Annotated[list, add_messages]  # add_messages = 追加而非覆盖
    step_count: int                           # 追踪执行了几步


# ── 第二步：初始化模型 ────────────────────────────────────
llm = ChatOpenAI(
    model="deepseek-chat",
    api_key=os.environ.get("DEEPSEEK_API_KEY"),
    base_url="https://api.deepseek.com",
)


# ── 第三步：定义节点（每个节点是一个函数）────────────────
# 节点接收 State，返回更新的字段（不用返回完整 State）

def chat_node(state: State) -> dict:
    """调用 LLM 生成回复"""
    print(f"  [chat_node] 第 {state['step_count']} 步，处理消息...")
    response = llm.invoke(state["messages"])
    return {
        "messages": [response],        # add_messages 会自动追加
        "step_count": state["step_count"] + 1
    }


def check_node(state: State) -> dict:
    """检查回复是否包含关键词，模拟条件判断"""
    last_message = state["messages"][-1].content
    print(f"  [check_node] 检查回复长度: {len(last_message)} 字符")
    return {"step_count": state["step_count"] + 1}


# ── 第四步：定义条件边（决定下一步去哪）─────────────────
def should_continue(state: State) -> str:
    """
    条件边：根据 State 决定下一个节点
    返回字符串 = 下一个节点的名字
    """
    last_message = state["messages"][-1].content
    if len(last_message) > 200:
        print("  [条件判断] 回复太长，跳转到 summarize_node")
        return "summarize"
    else:
        print("  [条件判断] 回复长度OK，直接结束")
        return "end"


def summarize_node(state: State) -> dict:
    """如果回复太长，让模型压缩一下"""
    print("  [summarize_node] 压缩回复...")
    last_content = state["messages"][-1].content
    prompt = f"请用50字以内总结这段话：{last_content}"
    response = llm.invoke([HumanMessage(content=prompt)])
    return {
        "messages": [AIMessage(content=f"[已压缩] {response.content}")],
        "step_count": state["step_count"] + 1
    }


# ── 第五步：构建图 ────────────────────────────────────────
def build_graph():
    graph = StateGraph(State)

    # 添加节点
    graph.add_node("chat", chat_node)
    graph.add_node("check", check_node)
    graph.add_node("summarize", summarize_node)

    # 设置入口节点
    graph.set_entry_point("chat")

    # 添加普通边（固定跳转）
    graph.add_edge("chat", "check")

    # 添加条件边（动态跳转）
    graph.add_conditional_edges(
        "check",                        # 从 check 节点出发
        should_continue,                # 调用这个函数决定去哪
        {
            "summarize": "summarize",   # 返回 "summarize" → 去 summarize 节点
            "end": END                  # 返回 "end" → 结束
        }
    )

    # summarize 完直接结束
    graph.add_edge("summarize", END)

    return graph.compile()


# ── 测试 ─────────────────────────────────────────────────
if __name__ == "__main__":
    app = build_graph()

    # 可视化图结构（打印 ASCII 图）
    print("图结构：")
    print(app.get_graph().draw_ascii())
    print()

    # 测试 1：短回复（不触发压缩）
    print("=" * 50)
    print("测试1: 短回复")
    result = app.invoke({
        "messages": [HumanMessage(content="用一句话说什么是Python")],
        "step_count": 1
    })
    print(f"\n最终回复: {result['messages'][-1].content}")
    print(f"总步数: {result['step_count']}")

    # 测试 2：长回复（触发压缩节点）
    print("\n" + "=" * 50)
    print("测试2: 长回复（会触发压缩）")
    result = app.invoke({
        "messages": [HumanMessage(content="详细解释计算机网络的TCP/IP协议栈，每一层都要说清楚")],
        "step_count": 1
    })
    print(f"\n最终回复: {result['messages'][-1].content}")
    print(f"总步数: {result['step_count']}")
