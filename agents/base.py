"""
BaseAgent：所有 Agent 的基类。

子类只需：
  1. 定义类变量 config: AgentConfig
  2. 如需自定义行为，override run_stream()

默认 run_stream() 实现：
  - 注入 system_prompt + 用户画像
  - 驱动 LangGraph ReAct 图
  - 流式 yield SSE 事件（tool / sources / text），不含 done
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import AsyncIterator

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage

from kb_config import get_user_profile

from .graph_utils import (
    AgentState, build_react_graph, db_client, emit_event,
)


# ── AgentConfig ───────────────────────────────────────────

@dataclass
class AgentConfig:
    name:          str
    label:         str
    description:   str
    system_prompt: str
    allowed_tools: tuple[str, ...] = field(default_factory=tuple)
    model:         str = "deepseek-chat"
    temperature:   float = 0.0
    source:        str = "builtin"   # "builtin" | "external"


# ── BaseAgent ─────────────────────────────────────────────

class BaseAgent:
    """
    内置 Agent 的默认实现。

    子类以类变量声明 config，__init__ 自动编译对应工具子集的 ReAct 图。
    如需不同图结构或完全自定义执行逻辑，override run_stream()。
    """

    config: AgentConfig   # 子类必须定义此类变量

    def __init__(self, extra_allowed: tuple[str, ...] = ()) -> None:
        # 合并类定义的固有工具 + Orchestrator 注入的 MCP 工具
        self._effective_tools: tuple[str, ...] = self.config.allowed_tools + extra_allowed
        self._graph = build_react_graph(self._effective_tools)

    # ── 主流式入口 ────────────────────────────────────────

    async def run_stream(
        self,
        user_input: str,
        user_id:    str,
        history:    list,
    ) -> AsyncIterator[str]:
        """
        异步生成器，yield SSE 事件字符串（tool / sources / text）。
        注意：不 yield skill 和 done，由 Orchestrator 负责。
        """
        profile      = get_user_profile(db_client, user_id)
        profile_note = f"\n\n【用户画像】\n{profile}" if profile else ""

        initial_state: AgentState = {
            "messages": [
                SystemMessage(content=self.config.system_prompt + profile_note),
                *history,
                HumanMessage(content=user_input),
            ],
            "user_id":           user_id,
            "active_tool_names": list(self._effective_tools),
            "last_sources":      [],
        }

        async for event in self._graph.astream_events(initial_state, version="v2"):
            kind = event["event"]
            node = event.get("metadata", {}).get("langgraph_node", "")

            # agent 节点：流式 token → text 事件
            if kind == "on_chat_model_stream" and node == "agent":
                token = event["data"]["chunk"].content
                if isinstance(token, str) and token:
                    yield emit_event("text", content=token)

            # agent 节点结束：有 tool_calls → tool 事件
            elif kind == "on_chain_end" and node == "agent":
                for msg in event["data"].get("output", {}).get("messages", []):
                    if isinstance(msg, AIMessage) and msg.tool_calls:
                        for tc in msg.tool_calls:
                            hint = tc["args"].get("query") or tc["args"].get("content") or ""
                            yield emit_event("tool", content=f"调用 {tc['name']}({hint!r})")

            # execute_tools 节点结束：sources 事件
            elif kind == "on_chain_end" and node == "execute_tools":
                sources = event["data"].get("output", {}).get("last_sources", [])
                if sources:
                    yield emit_event("sources", sources=sources)

    # ── 元信息（供 /skills API 使用） ─────────────────────

    def to_info_dict(self) -> dict:
        return {
            "name":          self.config.name,
            "label":         self.config.label,
            "description":   self.config.description,
            "allowed_tools": list(self._effective_tools),  # 含注入的 MCP 工具
            "source":        self.config.source,
            "adapter":       None,
        }
