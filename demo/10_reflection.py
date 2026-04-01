"""
Demo 10: 反思纠错闭环
目标：Agent 答错或答不出时，能自我检查并重试

问题回顾：Demo 6/7/9 中"代码测试覆盖率"始终检索失败
原因：第一次检索 query 不够精准，没命中正确文档

反思循环：
  生成回答
      ↓
  [反思节点] 评估回答质量
      ↓ 不满意（改变检索策略重试）
  [重新检索]
      ↓ 满意 或 超过最大重试次数
  最终输出

关键：反思节点不只判断"对不对"，还要给出"怎么改进"
"""
import os
from openai import OpenAI
from langgraph.graph import StateGraph, END
from typing import TypedDict, Annotated
from langgraph.graph.message import add_messages
from langchain_core.messages import HumanMessage, AIMessage
from kb_config import get_kb_collection

os.environ["OPENAI_API_KEY"] = os.environ.get("DEEPSEEK_API_KEY", "")
os.environ["OPENAI_BASE_URL"] = "https://api.deepseek.com"

llm = OpenAI(
    api_key=os.environ.get("DEEPSEEK_API_KEY"),
    base_url="https://api.deepseek.com"
)

try:
    kb_collection = get_kb_collection()
except:
    kb_collection = None


# ── State ─────────────────────────────────────────────────
class State(TypedDict):
    messages: Annotated[list, add_messages]
    question: str           # 原始问题
    search_query: str       # 当前检索词（反思后会改变）
    retrieved_docs: str     # 检索到的文档
    answer: str             # 当前答案
    reflection: str         # 反思意见
    retry_count: int        # 已重试次数
    max_retries: int        # 最大重试次数


# ── 工具 ──────────────────────────────────────────────────
def search_kb(query: str) -> str:
    if not kb_collection:
        return "知识库未初始化"
    results = kb_collection.query(query_texts=[query], n_results=3)
    if not results["ids"][0]:
        return "未找到相关文档"
    return "\n\n".join([
        f"【{results['metadatas'][0][i]['topic']}】\n{results['documents'][0][i]}"
        for i in range(len(results["ids"][0]))
    ])


# ── 节点1：检索节点 ───────────────────────────────────────
def retrieve_node(state: State) -> dict:
    query = state["search_query"]
    print(f"  [检索] query: '{query}'")
    docs = search_kb(query)
    # 只打印前60字
    preview = docs[:60].replace('\n', ' ')
    print(f"  [文档] {preview}...")
    return {"retrieved_docs": docs}


# ── 节点2：生成节点 ───────────────────────────────────────
def generate_node(state: State) -> dict:
    response = llm.chat.completions.create(
        model="deepseek-chat",
        messages=[
            {
                "role": "system",
                "content": (
                    "你是公司内部助手，只根据提供的文档回答。\n"
                    "如果文档中没有答案，明确说'文档中未找到相关信息'。\n"
                    f"【相关文档】\n{state['retrieved_docs']}"
                )
            },
            {"role": "user", "content": state["question"]}
        ]
    )
    answer = response.choices[0].message.content
    print(f"  [回答] {answer[:60]}...")
    return {"answer": answer}


# ── 节点3：反思节点（核心）────────────────────────────────
def reflect_node(state: State) -> dict:
    """
    评估回答质量，给出改进建议
    返回结构：
      quality: good / bad
      reason: 问题所在
      new_query: 建议的新检索词
    """
    response = llm.chat.completions.create(
        model="deepseek-chat",
        messages=[
            {
                "role": "system",
                "content": (
                    "你是一个质检员，评估 AI 的回答是否充分回答了用户问题。\n"
                    "返回 JSON 格式（不要加```）：\n"
                    '{"quality": "good/bad", "reason": "...", "new_query": "..."}\n\n'
                    "quality=bad 的情况：\n"
                    "- 回答包含'未找到'、'没有相关信息'等\n"
                    "- 回答与问题不相关\n"
                    "- 回答过于笼统，缺少具体数据\n\n"
                    "new_query：如果 quality=bad，给出一个不同角度的检索词，"
                    "尽量使用文档中可能出现的专业词汇"
                )
            },
            {
                "role": "user",
                "content": (
                    f"用户问题：{state['question']}\n\n"
                    f"AI 回答：{state['answer']}"
                )
            }
        ]
    )

    import json
    try:
        result = json.loads(response.choices[0].message.content)
        quality = result.get("quality", "good")
        reason = result.get("reason", "")
        new_query = result.get("new_query", state["question"])
    except:
        quality = "good"
        reason = ""
        new_query = state["question"]

    print(f"  [反思] quality={quality} | reason={reason[:40]}")

    return {
        "reflection": quality,
        "search_query": new_query,
        "retry_count": state["retry_count"] + 1
    }


# ── 条件边：决定继续重试还是结束 ─────────────────────────
def should_retry(state: State) -> str:
    if (state["reflection"] == "bad"
            and state["retry_count"] < state["max_retries"]):
        print(f"  [决策] 重试（第 {state['retry_count']} 次）")
        return "retry"
    print(f"  [决策] 输出最终答案")
    return "end"


# ── 最终输出节点 ──────────────────────────────────────────
def output_node(state: State) -> dict:
    final = state["answer"]
    if state["retry_count"] > 1:
        final += f"\n\n（经过 {state['retry_count']-1} 次反思优化）"
    return {"messages": [AIMessage(content=final)]}


# ── 构建图 ────────────────────────────────────────────────
def build_graph():
    graph = StateGraph(State)

    graph.add_node("retrieve", retrieve_node)
    graph.add_node("generate", generate_node)
    graph.add_node("reflect",  reflect_node)
    graph.add_node("output",   output_node)

    graph.set_entry_point("retrieve")
    graph.add_edge("retrieve", "generate")
    graph.add_edge("generate", "reflect")

    graph.add_conditional_edges(
        "reflect",
        should_retry,
        {
            "retry": "retrieve",   # 重试：用新 query 重新检索
            "end":   "output"      # 结束：输出最终答案
        }
    )

    graph.add_edge("output", END)
    return graph.compile()


# ── 测试 ─────────────────────────────────────────────────
def ask(app, question: str):
    print(f"\n{'='*50}")
    print(f"问题: {question}")
    print("-" * 50)
    result = app.invoke({
        "messages": [],
        "question": question,
        "search_query": question,   # 初始检索词 = 原始问题
        "retrieved_docs": "",
        "answer": "",
        "reflection": "",
        "retry_count": 0,
        "max_retries": 3            # 最多重试3次
    })
    print(f"\n最终答案: {result['messages'][-1].content}")


if __name__ == "__main__":
    app = build_graph()

    print("图结构:")
    print(app.get_graph().draw_ascii())

    # 测试1：容易检索到的问题（不需要反思）
    ask(app, "出差住宿费最多多少？")

    # 测试2：Demo 6 中失败的问题（需要反思重试）
    ask(app, "代码单元测试覆盖率要求是多少？")

    # 测试3：多步推理
    ask(app, "周五下午能不能上线新功能？")
