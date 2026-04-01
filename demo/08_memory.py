"""
Demo 8: 记忆管理
目标：让 Agent 跨会话记住用户信息

两种记忆：
  短期记忆：当前对话历史（已掌握，就是 messages 列表）
  长期记忆：跨会话持久化，用向量库存储重要信息

长期记忆的流程：
  对话中 → 提取重要信息 → 存入向量库
  下次对话开始 → 从向量库检索相关记忆 → 注入 System Prompt
"""
import os
import json
import datetime
import chromadb
from openai import OpenAI

llm = OpenAI(
    api_key=os.environ.get("DEEPSEEK_API_KEY"),
    base_url="https://api.deepseek.com"
)

# 用独立的 collection 存记忆，和知识库分开
chroma_client = chromadb.PersistentClient(path="./chroma_db")
try:
    memory_collection = chroma_client.get_collection("user_memory")
except:
    memory_collection = chroma_client.create_collection("user_memory")


# ── 记忆操作 ─────────────────────────────────────────────

def save_memory(content: str, user_id: str = "default") -> str:
    """将重要信息存入长期记忆"""
    memory_id = f"{user_id}_{datetime.datetime.now().strftime('%Y%m%d%H%M%S%f')}"
    memory_collection.add(
        ids=[memory_id],
        documents=[content],
        metadatas={
            "user_id": user_id,
            "created_at": datetime.datetime.now().isoformat()
        }
    )
    return f"已记住：{content}"


def retrieve_memory(query: str, user_id: str = "default", top_k: int = 3) -> str:
    """根据当前对话检索相关记忆"""
    count = memory_collection.count()
    if count == 0:
        return "暂无历史记忆"

    results = memory_collection.query(
        query_texts=[query],
        n_results=min(top_k, count),
        where={"user_id": user_id}
    )

    if not results["ids"][0]:
        return "未找到相关记忆"

    memories = []
    for i, doc in enumerate(results["documents"][0]):
        created_at = results["metadatas"][0][i]["created_at"][:10]
        memories.append(f"[{created_at}] {doc}")

    return "\n".join(memories)


def list_all_memories(user_id: str = "default") -> str:
    """列出所有记忆（调试用）"""
    count = memory_collection.count()
    if count == 0:
        return "记忆库为空"

    results = memory_collection.get(where={"user_id": user_id})
    if not results["ids"]:
        return "没有该用户的记忆"

    memories = []
    for i, doc in enumerate(results["documents"]):
        created_at = results["metadatas"][i]["created_at"][:10]
        memories.append(f"- [{created_at}] {doc}")

    return "\n".join(memories)


def clear_memories(user_id: str = "default") -> str:
    """清空记忆（测试用）"""
    results = memory_collection.get(where={"user_id": user_id})
    if results["ids"]:
        memory_collection.delete(ids=results["ids"])
    return "记忆已清空"


# ── 工具定义 ─────────────────────────────────────────────
TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "save_memory",
            "description": (
                "将重要信息保存到长期记忆中。"
                "当用户提到个人信息、偏好、重要事项时主动调用。"
                "例如：姓名、工龄、职位、技术偏好、待办事项等。"
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "content": {
                        "type": "string",
                        "description": "要记住的具体内容，用一句话描述"
                    }
                },
                "required": ["content"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "retrieve_memory",
            "description": "检索与当前话题相关的历史记忆",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "检索关键词"
                    }
                },
                "required": ["query"]
            }
        }
    }
]


def execute_tool(name: str, args: dict) -> str:
    if name == "save_memory":
        return save_memory(args["content"])
    elif name == "retrieve_memory":
        return retrieve_memory(args["query"])
    return f"未知工具: {name}"


# ── 构建含记忆的 System Prompt ────────────────────────────
def build_system_prompt(user_query: str) -> str:
    """在每轮对话开始前，检索相关记忆注入 System Prompt"""
    relevant_memories = retrieve_memory(user_query)

    base_prompt = "你是一个私人助手，能记住用户的重要信息。回答简洁，用中文。"

    if relevant_memories and relevant_memories not in ("暂无历史记忆", "未找到相关记忆"):
        return f"""{base_prompt}

【你记得关于用户的这些信息】
{relevant_memories}

请利用以上记忆更好地回答用户问题。当用户告知新的重要信息时，主动调用 save_memory 工具保存。"""
    else:
        return f"{base_prompt}\n当用户告知重要信息时，主动调用 save_memory 工具保存。"


# ── Agent 主循环 ──────────────────────────────────────────
def run():
    print("记忆 Agent（输入 'quit' 退出，'memories' 查看所有记忆，'clear' 清空记忆）")
    print("=" * 50)

    # 每次启动显示已有记忆
    all_mem = list_all_memories()
    if all_mem != "记忆库为空":
        print(f"[已有记忆]\n{all_mem}\n")

    messages = []

    while True:
        user_input = input("\n你: ").strip()

        if user_input.lower() == "quit":
            break
        if user_input.lower() == "memories":
            print(f"[所有记忆]\n{list_all_memories()}")
            continue
        if user_input.lower() == "clear":
            print(clear_memories())
            continue
        if not user_input:
            continue

        # 每轮动态构建 System Prompt（注入相关记忆）
        system_prompt = build_system_prompt(user_input)
        current_messages = [
            {"role": "system", "content": system_prompt},
            *messages,
            {"role": "user", "content": user_input}
        ]

        # Agent 循环
        while True:
            response = llm.chat.completions.create(
                model="deepseek-chat",
                messages=current_messages,
                tools=TOOLS,
                tool_choice="auto"
            )

            choice = response.choices[0]
            current_messages.append(choice.message)

            if choice.finish_reason == "tool_calls":
                for tool_call in choice.message.tool_calls:
                    name = tool_call.function.name
                    args = json.loads(tool_call.function.arguments)
                    result = execute_tool(name, args)
                    print(f"  → [{name}] {args.get('content') or args.get('query', '')}")
                    print(f"  ← {result}")

                    current_messages.append({
                        "role": "tool",
                        "tool_call_id": tool_call.id,
                        "content": result
                    })

            elif choice.finish_reason == "stop":
                reply = choice.message.content
                print(f"\nAgent: {reply}")

                # 保存本轮对话到短期记忆
                messages.append({"role": "user", "content": user_input})
                messages.append({"role": "assistant", "content": reply})
                break


if __name__ == "__main__":
    run()
