"""
ReAct Agent：基于 LangGraph 实现图驱动的推理与工具调用循环。

图结构：
  START → agent → execute_tools → agent → ... → END

  - agent 节点       : 调用 LLM（绑定工具），流式输出 token
  - execute_tools 节点: 执行工具调用，收集 sources
  - 条件边           : agent 有 tool_calls → execute_tools，否则 → END
"""
from __future__ import annotations

import datetime
import json
import os
import threading
from typing import Annotated, Literal

import redis
from langchain_core.messages import (
    AIMessage, BaseMessage, HumanMessage, SystemMessage, ToolMessage,
)
from langchain_openai import ChatOpenAI
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from openai import OpenAI
from typing_extensions import TypedDict

from kb_config import (
    embed, ensure_mem_collection, get_db_client, get_mem_collection,
    get_user_profile,
)
from rag_pipeline import HybridRetriever
from skills import get_skill, list_skills
from skills.external_adapter import call_mcp_tool
from user_profile import update_profile_background

# ── 初始化 ────────────────────────────────────────────────

# ChatOpenAI：供 LangGraph agent 节点使用，支持 astream_events token 级流式
llm = ChatOpenAI(
    model="deepseek-chat",
    api_key=os.environ.get("DEEPSEEK_API_KEY"),
    base_url="https://api.deepseek.com",
    streaming=True,
)

# 原生 OpenAI 客户端：供技能路由、HybridRetriever 使用（非图节点，不需要 LangChain）
_raw_llm = OpenAI(
    api_key=os.environ.get("DEEPSEEK_API_KEY"),
    base_url="https://api.deepseek.com",
)

redis_client = redis.Redis(
    host=os.environ.get("REDIS_HOST", "localhost"),
    port=int(os.environ.get("REDIS_PORT", 6379)),
    decode_responses=True,
)
HISTORY_MAX_TURNS = 10
HISTORY_TTL = 60 * 60 * 2

db_client = get_db_client()
hybrid_retriever = HybridRetriever(alpha=0.7, use_rerank=True, llm=_raw_llm)


# ── AgentState ────────────────────────────────────────────

class AgentState(TypedDict):
    messages:          Annotated[list[BaseMessage], add_messages]
    user_id:           str
    active_tool_names: list[str]
    last_sources:      list[dict]   # 本轮 execute_tools 产生的 sources（每次覆盖）


# ── 工具定义 ──────────────────────────────────────────────

from langchain_core.tools import tool as lc_tool


@lc_tool
def hybrid_search(query: str, top_k: int = 8, rerank_top_n: int = 5) -> str:
    """在知识库中执行混合检索（向量+BM25+Rerank），返回最相关的文档块。
所有用户问题都必须先调用此工具检索，再根据结果回答。"""
    # 实际执行在 execute_tools_node，此处仅提供 schema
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


_ALL_TOOLS = [hybrid_search, save_memory, get_memories]


# ── 工具执行逻辑 ──────────────────────────────────────────

def _format_hybrid_results(docs: list) -> tuple[str, list]:
    """将 hybrid_search 返回的 doc 列表格式化为 LLM 上下文字符串和 sources 列表。"""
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


def _execute_tool(tool_name: str, args: dict, user_id: str) -> tuple[str, list | None]:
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

    return f"未知工具：{tool_name}", None


# ── 图节点 ────────────────────────────────────────────────

def call_model_node(state: AgentState) -> dict:
    """agent 节点：按技能允许的工具集绑定 LLM，调用并返回 AIMessage。"""
    active_tools = [t for t in _ALL_TOOLS if t.name in state["active_tool_names"]]
    bound_llm    = llm.bind_tools(active_tools) if active_tools else llm
    response     = bound_llm.invoke(state["messages"])
    return {"messages": [response], "last_sources": []}


def execute_tools_node(state: AgentState) -> dict:
    """execute_tools 节点：执行所有 tool_calls，收集 sources，返回 ToolMessage 列表。"""
    last_msg   = state["messages"][-1]
    tool_calls = getattr(last_msg, "tool_calls", [])
    user_id    = state["user_id"]

    tool_messages: list[ToolMessage] = []
    sources: list[dict] = []

    for tc in tool_calls:
        result_text, tc_sources = _execute_tool(tc["name"], tc["args"], user_id)
        if tc_sources:
            sources.extend(tc_sources)
        tool_messages.append(ToolMessage(content=result_text, tool_call_id=tc["id"]))

    return {"messages": tool_messages, "last_sources": sources}


def _should_continue(state: AgentState) -> Literal["execute_tools", "__end__"]:
    last_msg = state["messages"][-1]
    if getattr(last_msg, "tool_calls", None):
        return "execute_tools"
    return END


# ── 图编译 ────────────────────────────────────────────────

_builder = StateGraph(AgentState)
_builder.add_node("agent",         call_model_node)
_builder.add_node("execute_tools", execute_tools_node)
_builder.add_edge(START, "agent")
_builder.add_conditional_edges("agent", _should_continue)
_builder.add_edge("execute_tools", "agent")

agent_graph = _builder.compile()


# ── 辅助函数 ──────────────────────────────────────────────

def emit_event(event_type: str, **payload) -> str:
    return f"data: {json.dumps({'type': event_type, **payload})}\n\n"


def _load_history(user_id: str) -> list[BaseMessage]:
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


def _save_history(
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


def _route_skill(user_input: str):
    """用 LLM 选择最合适的技能，失败时降级到 general。"""
    candidates = list_skills()
    if len(candidates) == 1:
        return candidates[0]

    skill_list = "\n".join(f"- {s.name}: {s.description}" for s in candidates)
    try:
        resp = _raw_llm.chat.completions.create(
            model="deepseek-chat",
            messages=[
                {
                    "role": "system",
                    "content": (
                        "根据用户问题，从以下技能中选择最合适的一个，"
                        "只输出技能的 name，不要输出其他内容：\n" + skill_list
                    ),
                },
                {"role": "user", "content": user_input},
            ],
            max_tokens=20,
            temperature=0.0,
        )
        name = resp.choices[0].message.content.strip()
        return get_skill(name)
    except Exception:
        pass

    try:
        return get_skill("general")
    except KeyError:
        return candidates[0]


# ── 流式 Agent 主入口 ─────────────────────────────────────

async def run_agent_stream(user_input: str, user_id: str):
    """
    LangGraph ReAct 主循环（异步 SSE 生成器）

    SSE 事件顺序：
      skill   → 路由结果（最先）
      tool    → 每次工具调用（agent 节点结束时，有 tool_calls 则发出）
      sources → 检索来源（execute_tools 节点结束时发出）
      text    → 流式答案 token（on_chat_model_stream，仅最终回答阶段）
      done    → 结束
    """
    # ── 技能路由（图外，同步）─────────────────────────────
    skill = _route_skill(user_input)
    yield emit_event("skill", name=skill.name, label=skill.label)

    # ── 外部 MCP 技能：不走图，直接调用 ──────────────────
    if skill.adapter == "mcp_stdio":
        yield emit_event("tool", content=f"调用外部技能「{skill.label}」")
        try:
            result = call_mcp_tool(skill.adapter_config, user_input)
        except Exception as e:
            result = f"外部技能调用失败：{e}"
        yield emit_event("text", content=result)
        yield emit_event("done")
        return

    # ── 准备初始状态 ──────────────────────────────────────
    history = _load_history(user_id)
    profile = get_user_profile(db_client, user_id)
    profile_note = f"\n\n【用户画像】\n{profile}" if profile else ""

    initial_state: AgentState = {
        "messages": [
            SystemMessage(content=skill.system_prompt + profile_note),
            *history,
            HumanMessage(content=user_input),
        ],
        "user_id":           user_id,
        "active_tool_names": list(skill.allowed_tools),
        "last_sources":      [],
    }

    # ── 流式执行图 ────────────────────────────────────────
    final_answer = ""

    async for event in agent_graph.astream_events(initial_state, version="v2"):
        kind = event["event"]
        node = event.get("metadata", {}).get("langgraph_node", "")

        # agent 节点：流式 token → 直接转发给前端
        if kind == "on_chat_model_stream" and node == "agent":
            token = event["data"]["chunk"].content
            if isinstance(token, str) and token:
                final_answer += token
                yield emit_event("text", content=token)

        # agent 节点结束：若有 tool_calls，发出 tool 事件并重置 final_answer
        elif kind == "on_chain_end" and node == "agent":
            for msg in event["data"].get("output", {}).get("messages", []):
                if isinstance(msg, AIMessage) and msg.tool_calls:
                    final_answer = ""   # 这轮是工具调用，非最终答案
                    for tc in msg.tool_calls:
                        hint = tc["args"].get("query") or tc["args"].get("content") or ""
                        yield emit_event("tool", content=f"调用 {tc['name']}({hint!r})")

        # execute_tools 节点结束：发出 sources 事件
        elif kind == "on_chain_end" and node == "execute_tools":
            sources = event["data"].get("output", {}).get("last_sources", [])
            if sources:
                yield emit_event("sources", sources=sources)

    # ── 写回历史，后台更新画像 ─────────────────────────────
    if final_answer:
        _save_history(user_id, user_input, final_answer, history)
        threading.Thread(
            target=update_profile_background,
            args=(user_id, user_input, final_answer),
            daemon=True,
        ).start()

    yield emit_event("done")
