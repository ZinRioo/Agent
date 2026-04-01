"""
Demo 7: RAG + Agent 集成
目标：让 Agent 把"查知识库"当成一个工具
      模型自动判断：这个问题需要查文档吗？

对比 Demo 6：
  Demo 6：每次都强制检索，无论问什么
  Demo 7：模型自己决定要不要检索（更智能）
"""
import os
import json
import chromadb
from openai import OpenAI

llm = OpenAI(
    api_key=os.environ.get("DEEPSEEK_API_KEY"),
    base_url="https://api.deepseek.com"
)

# 复用 Demo 6 建好的向量库
chroma_client = chromadb.PersistentClient(path="./chroma_db")
collection = chroma_client.get_collection("company_docs")


# ── 工具函数 ─────────────────────────────────────────────

def search_knowledge_base(query: str, top_k: int = 3) -> str:
    """在公司知识库中检索相关信息"""
    results = collection.query(
        query_texts=[query],
        n_results=top_k
    )

    if not results["ids"][0]:
        return "知识库中未找到相关信息"

    output = []
    for i in range(len(results["ids"][0])):
        topic = results["metadatas"][0][i]["topic"]
        text = results["documents"][0][i]
        output.append(f"【{topic}】{text}")

    return "\n\n".join(output)


def get_current_time() -> str:
    import datetime
    return datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def calculator(expression: str) -> str:
    try:
        return str(eval(expression))
    except Exception as e:
        return f"计算错误: {e}"


# ── 工具定义 ─────────────────────────────────────────────
TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "search_knowledge_base",
            "description": (
                "在公司内部知识库中搜索信息。"
                "当用户询问公司政策、规范、流程、假期、报销、绩效等内部事务时使用。"
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "搜索关键词，用自然语言描述你想查的内容"
                    },
                    "top_k": {
                        "type": "integer",
                        "description": "返回最相关的前K个结果，默认3",
                        "default": 3
                    }
                },
                "required": ["query"]
            }
        }
    },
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
    }
]


def execute_tool(name: str, args: dict) -> str:
    if name == "search_knowledge_base":
        return search_knowledge_base(args["query"], args.get("top_k", 3))
    elif name == "get_current_time":
        return get_current_time()
    elif name == "calculator":
        return calculator(args["expression"])
    return f"未知工具: {name}"


# ── Agent 循环 ────────────────────────────────────────────
def run_agent():
    messages = [
        {
            "role": "system",
            "content": (
                "你是公司的智能助手。"
                "回答公司内部事务时，必须先查询知识库，基于文档内容回答，不要凭空猜测。"
                "对于普通问题（时间、计算等）直接使用对应工具。"
                "回答简洁，用中文。"
            )
        }
    ]

    print("公司知识库 Agent（输入 'quit' 退出）")
    print("可以问：公司政策、假期、报销、技术规范等")
    print("=" * 50)

    while True:
        user_input = input("\n你: ").strip()
        if user_input.lower() == "quit":
            break
        if not user_input:
            continue

        messages.append({"role": "user", "content": user_input})

        # Agent 循环
        while True:
            response = llm.chat.completions.create(
                model="deepseek-chat",
                messages=messages,
                tools=TOOLS,
                tool_choice="auto"
            )

            choice = response.choices[0]
            messages.append(choice.message)

            if choice.finish_reason == "tool_calls":
                for tool_call in choice.message.tool_calls:
                    name = tool_call.function.name
                    args = json.loads(tool_call.function.arguments)
                    print(f"  → [{name}] 查询: {args.get('query') or args}")
                    result = execute_tool(name, args)
                    # 只打印结果前80字，避免刷屏
                    print(f"  ← 找到: {result[:80]}...")

                    messages.append({
                        "role": "tool",
                        "tool_call_id": tool_call.id,
                        "content": result
                    })

            elif choice.finish_reason == "stop":
                print(f"\nAgent: {choice.message.content}")
                break


if __name__ == "__main__":
    run_agent()
