"""
共享基础设施：LLM 客户端、Redis、DB、工具定义、AgentState、图构建工具函数。
所有内置 Agent 从此模块导入，避免重复初始化。
"""
from __future__ import annotations

import datetime
import json
import os
from typing import Annotated, Literal

import redis
from langchain_core.messages import (
    AIMessage, BaseMessage, HumanMessage, SystemMessage, ToolMessage,
)
from langchain_core.tools import tool as lc_tool
from langchain_openai import ChatOpenAI
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from openai import OpenAI
from typing_extensions import TypedDict

from kb_config import embed, ensure_mem_collection, get_db_client, get_mem_collection
from rag_pipeline import HybridRetriever


# ── LLM 客户端 ────────────────────────────────────────────

# ChatOpenAI：供 LangGraph agent 节点使用，支持 astream_events token 级流式
llm = ChatOpenAI(
    model="deepseek-chat",
    api_key=os.environ.get("DEEPSEEK_API_KEY"),
    base_url="https://api.deepseek.com",
    streaming=True,
)

# 原生 OpenAI 客户端：供路由、HybridRetriever 使用
raw_llm = OpenAI(
    api_key=os.environ.get("DEEPSEEK_API_KEY"),
    base_url="https://api.deepseek.com",
)


# ── Redis ─────────────────────────────────────────────────

redis_client = redis.Redis(
    host=os.environ.get("REDIS_HOST", "localhost"),
    port=int(os.environ.get("REDIS_PORT", 6379)),
    decode_responses=True,
)
HISTORY_MAX_TURNS = 10
HISTORY_TTL = 60 * 60 * 2


# ── DB + 混合检索 ─────────────────────────────────────────

db_client = get_db_client()
hybrid_retriever = HybridRetriever(alpha=0.7, use_rerank=True, llm=raw_llm)


# ── AgentState ────────────────────────────────────────────

class AgentState(TypedDict):
    messages:          Annotated[list[BaseMessage], add_messages]
    user_id:           str
    active_tool_names: list[str]
    last_sources:      list[dict]


# ── 工具定义 ──────────────────────────────────────────────

@lc_tool
def hybrid_search(query: str, top_k: int = 8, rerank_top_n: int = 5) -> str:
    """在知识库中执行混合检索（向量+BM25+Rerank），返回最相关的文档块。
所有用户问题都必须先调用此工具检索，再根据结果回答。"""
    return ""


@lc_tool
def save_memory(content: str) -> str:
    """将用户提供的重要个人信息保存到长期记忆，以便跨会话使用。
适用于：用户主动告知姓名、职位、偏好、待办等需要长期记忆的信息。"""
    return ""


@lc_tool
def get_memories(query: str, top_k: int = 3) -> str:
    """从用户的长期记忆库中检索相关信息。
适用于：用户询问之前说过的内容，或需要结合用户个人信息个性化回答时。"""
    return ""


# ── MCP 工具动态加载 ──────────────────────────────────────

def _make_mcp_tool(skill):
    """将一个启用的 MCP 外部技能包装为 LangChain StructuredTool。"""
    from langchain_core.tools import StructuredTool
    adapter_config = skill.adapter_config  # 闭包捕获，每个工具独立

    def _invoke(query: str) -> str:
        from skills.external_adapter import call_mcp_tool
        return call_mcp_tool(adapter_config, query)

    _invoke.__name__ = skill.name
    return StructuredTool.from_function(
        func=_invoke,
        name=skill.name,
        description=skill.description,
    )


def _load_mcp_tools() -> list:
    """从 external_skills.json 加载所有已启用的 MCP 技能工具。"""
    try:
        from skills import list_skills
        return [_make_mcp_tool(s) for s in list_skills() if s.adapter == "mcp_stdio"]
    except Exception:
        return []


MCP_TOOLS: list = _load_mcp_tools()

_BUILTIN_TOOLS = [hybrid_search, save_memory, get_memories]
ALL_TOOLS = _BUILTIN_TOOLS + MCP_TOOLS
TOOL_MAP  = {t.name: t for t in ALL_TOOLS}


# ── 工具执行 ──────────────────────────────────────────────

def _format_hybrid_results(docs: list) -> tuple[str, list]:
    if not docs:
        return "未找到相关文档。", []
    lines, sources = [], []
    for i, item in enumerate(docs, 1):
        doc   = item["doc"]
        topic = doc.get("topic", "")
        text  = doc.get("text", "")
        lines.append(f"[{i}]【{topic}】\n{text}")
        sources.append({
            "ref":         f"[{i}]",
            "doc_id":      doc.get("doc_id", doc.get("id", "")),
            "topic":       topic,
            "title":       doc.get("title", ""),
            "source_type": doc.get("source_type", ""),
            "snippet":     text[:80],
        })
    return "\n\n".join(lines), sources


def execute_tool(tool_name: str, args: dict, user_id: str) -> tuple[str, list | None]:
    """执行工具，返回 (result_text, sources_or_None)。"""
    if tool_name == "hybrid_search":
        docs = hybrid_retriever.search(
            args.get("query", ""),
            top_k=int(args.get("top_k", 8)),
            rerank_top_n=int(args.get("rerank_top_n", 5)),
        )
        return _format_hybrid_results(docs)

    elif tool_name == "get_memories":
        ensure_mem_collection(db_client, user_id)
        mem_col = get_mem_collection(user_id)
        stats   = db_client.get_collection_stats(mem_col)
        if stats["row_count"] == 0:
            return "暂无相关记忆。", None
        vec     = embed([args.get("query", "")])[0]
        results = db_client.search(
            mem_col, [vec],
            limit=min(int(args.get("top_k", 3)), stats["row_count"]),
            output_fields=["text", "created_at"],
        )
        hits       = results[0] if results else []
        profile_id = f"profile_{user_id}"
        hits       = [h for h in hits if h.get("id") != profile_id]
        if not hits:
            return "暂无相关记忆。", None
        return "\n".join(
            f"[{h['entity']['created_at'][:10]}] {h['entity']['text']}"
            for h in hits
        ), None

    elif tool_name == "save_memory":
        content = args.get("content", "")
        if not content:
            return "保存失败：内容为空。", None
        ensure_mem_collection(db_client, user_id)
        mem_col = get_mem_collection(user_id)
        now_utc = datetime.datetime.now(datetime.timezone.utc)
        mem_id  = f"mem_{now_utc.strftime('%Y%m%d%H%M%S%f')}"
        vec     = embed([content])[0]
        db_client.insert(mem_col, [{
            "id":         mem_id,
            "vector":     vec,
            "text":       content,
            "created_at": now_utc.isoformat(),
        }])
        return f"已保存：{content}", None

    # MCP 或其他动态注册工具——通过 LangChain StructuredTool 调用
    tool = TOOL_MAP.get(tool_name)
    if tool:
        try:
            result = tool.invoke(args)
            return str(result), None
        except Exception as e:
            return f"工具调用失败：{e}", None

    return f"未知工具：{tool_name}", None


# ── 图构建 ────────────────────────────────────────────────

def build_react_graph(allowed_tool_names: tuple[str, ...]):
    """
    构建标准 ReAct 图（agent → execute_tools → agent → END）。
    allowed_tool_names 决定本图绑定的工具子集，闭包捕获，线程安全。
    """
    active_tools = [t for t in ALL_TOOLS if t.name in allowed_tool_names]

    def call_model(state: AgentState) -> dict:
        bound    = llm.bind_tools(active_tools) if active_tools else llm
        response = bound.invoke(state["messages"])
        return {"messages": [response], "last_sources": []}

    def execute_tools_node(state: AgentState) -> dict:
        last_msg   = state["messages"][-1]
        tool_calls = getattr(last_msg, "tool_calls", [])
        tool_messages: list[ToolMessage] = []
        sources: list[dict] = []
        for tc in tool_calls:
            result_text, tc_sources = execute_tool(tc["name"], tc["args"], state["user_id"])
            if tc_sources:
                sources.extend(tc_sources)
            tool_messages.append(ToolMessage(content=result_text, tool_call_id=tc["id"]))
        return {"messages": tool_messages, "last_sources": sources}

    def should_continue(state: AgentState) -> Literal["execute_tools", "__end__"]:
        if getattr(state["messages"][-1], "tool_calls", None):
            return "execute_tools"
        return END

    builder = StateGraph(AgentState)
    builder.add_node("agent",         call_model)
    builder.add_node("execute_tools", execute_tools_node)
    builder.add_edge(START, "agent")
    builder.add_conditional_edges("agent", should_continue)
    builder.add_edge("execute_tools", "agent")
    return builder.compile()


# ── SSE 工具函数 ──────────────────────────────────────────

def emit_event(event_type: str, **payload) -> str:
    return f"data: {json.dumps({'type': event_type, **payload}, ensure_ascii=False)}\n\n"


# ── 对话历史 ──────────────────────────────────────────────

def load_history(user_id: str) -> list[BaseMessage]:
    """从 Redis 加载对话历史，转为 LangChain BaseMessage 列表。"""
    try:
        raw = redis_client.get(f"history:{user_id}")
        if not raw:
            return []
        msgs = []
        for m in json.loads(raw):
            if m["role"] == "user":
                msgs.append(HumanMessage(content=m["content"]))
            elif m["role"] == "assistant":
                msgs.append(AIMessage(content=m["content"]))
        return msgs
    except Exception:
        return []


def save_history(
    user_id: str,
    user_input: str,
    final_answer: str,
    prev_history: list[BaseMessage],
) -> None:
    """将本轮对话追加写回 Redis，保留最近 N 轮。"""
    try:
        history_dicts = []
        for m in prev_history:
            if isinstance(m, HumanMessage):
                history_dicts.append({"role": "user",      "content": m.content})
            elif isinstance(m, AIMessage):
                history_dicts.append({"role": "assistant", "content": m.content})
        history_dicts.append({"role": "user",      "content": user_input})
        history_dicts.append({"role": "assistant", "content": final_answer})
        history_dicts = history_dicts[-(HISTORY_MAX_TURNS * 2):]
        redis_client.setex(
            f"history:{user_id}",
            HISTORY_TTL,
            json.dumps(history_dicts, ensure_ascii=False),
        )
    except Exception:
        pass
