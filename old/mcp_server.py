"""
MCP Server：把项目能力暴露为标准 MCP 工具
外部客户端（Cursor / Claude Desktop / 其他 Agent）可直接调用

暴露的工具：
  search_kb       - 查询公司知识库
  save_memory     - 保存用户信息到长期记忆
  get_memories    - 检索历史记忆
  ask_agent       - 完整 RAG+反思 Agent 问答
"""
import os
import sys
import json
import datetime
import asyncio
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from openai import OpenAI
from mcp.server import Server
from mcp.server.stdio import stdio_server
from mcp import types
from kb_config import (
    get_milvus_client, embed, ensure_mem_collection,
    KB_COLLECTION, MEM_COLLECTION, search_kb_milvus
)

# ── 初始化 ────────────────────────────────────────────────
llm = OpenAI(
    api_key=os.environ.get("DEEPSEEK_API_KEY"),
    base_url="https://api.deepseek.com"
)

milvus_client = get_milvus_client()
ensure_mem_collection(milvus_client)

# ── 工具实现 ──────────────────────────────────────────────

def _search_kb(query: str, top_k: int = 3) -> str:
    _, docs_str = search_kb_milvus(milvus_client, query, top_k)
    return docs_str


def _save_memory(content: str) -> str:
    mem_id = f"mem_{datetime.datetime.now().strftime('%Y%m%d%H%M%S%f')}"
    vec = embed([content])[0]
    milvus_client.insert(MEM_COLLECTION, [{
        "id": mem_id,
        "vector": vec,
        "text": content,
        "created_at": datetime.datetime.now().isoformat()
    }])
    return f"已保存：{content}"


def _get_memories(query: str, top_k: int = 3) -> str:
    stats = milvus_client.get_collection_stats(MEM_COLLECTION)
    if stats["row_count"] == 0:
        return "暂无记忆"
    vec = embed([query])[0]
    results = milvus_client.search(
        MEM_COLLECTION, [vec],
        limit=min(top_k, stats["row_count"]),
        output_fields=["text", "created_at"]
    )
    hits = results[0] if results else []
    if not hits:
        return "未找到相关记忆"
    return "\n".join([
        f"[{h['entity']['created_at'][:10]}] {h['entity']['text']}"
        for h in hits
    ])


def _ask_agent(question: str) -> str:
    """带反思的完整 RAG 问答"""
    search_query = question
    max_retries = 3

    for attempt in range(max_retries):
        # 检索
        docs = _search_kb(search_query)

        # 生成
        resp = llm.chat.completions.create(
            model="deepseek-chat",
            messages=[
                {
                    "role": "system",
                    "content": (
                        "你是公司内部助手，只根据以下文档回答。\n"
                        "如果文档中没有答案，明确说'文档中未找到相关信息'。\n"
                        f"【相关文档】\n{docs}"
                    )
                },
                {"role": "user", "content": question}
            ]
        )
        answer = resp.choices[0].message.content

        # 反思
        reflect_resp = llm.chat.completions.create(
            model="deepseek-chat",
            messages=[
                {
                    "role": "system",
                    "content": (
                        "评估回答质量，返回 JSON（不要加```）：\n"
                        '{"quality": "good/bad", "new_query": "..."}\n'
                        "quality=bad：回答包含'未找到'或内容不相关。\n"
                        "new_query：quality=bad 时给出新的检索词。"
                    )
                },
                {
                    "role": "user",
                    "content": f"问题：{question}\n回答：{answer}"
                }
            ]
        )

        try:
            result = json.loads(reflect_resp.choices[0].message.content)
            if result.get("quality") == "good":
                return answer
            search_query = result.get("new_query", question)
        except:
            return answer

    return answer


# ── MCP Server ────────────────────────────────────────────
server = Server("company-agent")


@server.list_tools()
async def list_tools() -> list[types.Tool]:
    """声明所有可用工具"""
    return [
        types.Tool(
            name="search_kb",
            description="在公司内部知识库中搜索信息。适用于查询公司政策、报销标准、技术规范、部署流程、绩效制度等内部文档。",
            inputSchema={
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "搜索关键词，如'出差报销标准'、'年假政策'"
                    },
                    "top_k": {
                        "type": "integer",
                        "description": "返回结果数量，默认3",
                        "default": 3
                    }
                },
                "required": ["query"]
            }
        ),
        types.Tool(
            name="save_memory",
            description="将重要信息保存到长期记忆。适用于记录用户姓名、职位、偏好、待办事项等需要跨会话记住的信息。",
            inputSchema={
                "type": "object",
                "properties": {
                    "content": {
                        "type": "string",
                        "description": "要记住的内容，一句话描述"
                    }
                },
                "required": ["content"]
            }
        ),
        types.Tool(
            name="get_memories",
            description="检索历史记忆中与当前话题相关的信息。",
            inputSchema={
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "检索关键词"
                    }
                },
                "required": ["query"]
            }
        ),
        types.Tool(
            name="ask_agent",
            description=(
                "向公司智能助手提问，自动检索知识库并经过反思优化后给出答案。"
                "比 search_kb 更智能，会自动判断检索效果并重试。"
                "适合复杂问题或不确定用哪个知识点时使用。"
            ),
            inputSchema={
                "type": "object",
                "properties": {
                    "question": {
                        "type": "string",
                        "description": "问题内容"
                    }
                },
                "required": ["question"]
            }
        )
    ]


@server.call_tool()
async def call_tool(name: str, arguments: dict) -> list[types.TextContent]:
    """执行工具调用"""
    try:
        if name == "search_kb":
            result = _search_kb(
                arguments["query"],
                arguments.get("top_k", 3)
            )
        elif name == "save_memory":
            result = _save_memory(arguments["content"])
        elif name == "get_memories":
            result = _get_memories(arguments["query"])
        elif name == "ask_agent":
            result = _ask_agent(arguments["question"])
        else:
            result = f"未知工具: {name}"
    except Exception as e:
        result = f"工具执行失败: {str(e)}"

    return [types.TextContent(type="text", text=result)]


# ── 启动 ──────────────────────────────────────────────────
async def main():
    print("Company Agent MCP Server 启动", file=sys.stderr)
    print("工具：search_kb / save_memory / get_memories / ask_agent", file=sys.stderr)
    async with stdio_server() as (read_stream, write_stream):
        await server.run(
            read_stream,
            write_stream,
            server.create_initialization_options()
        )

if __name__ == "__main__":
    asyncio.run(main())
