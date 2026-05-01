"""
Orchestrator：多 Agent 的路由与委托中心。

职责：
  1. 启动时将已启用的 MCP 工具注入到适合的 Agent（kb / general）
  2. 用 LLM 将用户输入路由到最合适的 Agent
  3. 委托 Agent 执行，转发 SSE 事件流
  4. 在图外统一处理对话历史读写和用户画像更新
  5. 对外暴露 run_agent_stream() / list_agents() / get_agent()

MCP 工具注入策略：
  - KnowledgeAgent  : hybrid_search + 所有 MCP 工具（知识库无答案时可联网/查文件）
  - GeneralAgent    : get_memories + 所有 MCP 工具（通用问答可使用外部工具）
  - MemoryAgent     : 仅 get_memories + save_memory（聚焦记忆任务，无需外部工具）
"""
from __future__ import annotations

import json
import threading
from typing import AsyncIterator

from user_profile import update_profile_background

from .base import BaseAgent
from .general_agent import GeneralAgent
from .graph_utils import MCP_TOOLS, emit_event, load_history, raw_llm, save_history
from .kb_agent import KnowledgeAgent
from .memory_agent import MemoryAgent


class Orchestrator:

    def __init__(self) -> None:
        # 所有已启用的 MCP 工具名（从 external_skills.json 动态加载）
        mcp_tool_names = tuple(t.name for t in MCP_TOOLS)

        self._agents: dict[str, BaseAgent] = {
            "kb":      KnowledgeAgent(extra_allowed=mcp_tool_names),
            "memory":  MemoryAgent(),
            "general": GeneralAgent(extra_allowed=mcp_tool_names),
        }

    # ── 注册表 ────────────────────────────────────────────

    def list_agents(self) -> list[BaseAgent]:
        return list(self._agents.values())

    def get_agent(self, name: str) -> BaseAgent:
        return self._agents[name]

    # ── 路由 ──────────────────────────────────────────────

    async def _route(self, user_input: str) -> BaseAgent:
        """用 LLM 从已注册 Agent 中选最合适的，失败时降级 general。"""
        agents = list(self._agents.values())
        if len(agents) == 1:
            return agents[0]

        agent_list = "\n".join(
            f"- {a.config.name}: {a.config.description}"
            for a in agents
        )
        try:
            resp = raw_llm.chat.completions.create(
                model="deepseek-chat",
                messages=[
                    {
                        "role": "system",
                        "content": (
                            "根据用户问题，从以下 Agent 中选择最合适的一个，"
                            "只输出 name，不要输出其他内容：\n" + agent_list
                        ),
                    },
                    {"role": "user", "content": user_input},
                ],
                max_tokens=20,
                temperature=0.0,
            )
            name = resp.choices[0].message.content.strip()
            if name in self._agents:
                return self._agents[name]
        except Exception:
            pass

        return self._agents.get("general", agents[0])

    # ── 主流式入口 ────────────────────────────────────────

    async def run_agent_stream(
        self, user_input: str, user_id: str
    ) -> AsyncIterator[str]:
        """
        完整的 SSE 流式入口，事件顺序：
          skill → tool* → sources* → text* → done
        """
        # 1. 路由
        agent = await self._route(user_input)
        yield emit_event("skill", name=agent.config.name, label=agent.config.label)

        # 2. 加载历史
        history = load_history(user_id)

        # 3. 委托 Agent 执行，同时收集 final_answer 用于历史写回
        final_answer_parts: list[str] = []

        async for chunk in agent.run_stream(user_input, user_id, history):
            try:
                payload = json.loads(chunk.removeprefix("data: ").rstrip())
                if payload.get("type") == "text":
                    final_answer_parts.append(payload.get("content", ""))
            except Exception:
                pass
            yield chunk

        # 4. 写回历史 + 后台更新画像
        final_answer = "".join(final_answer_parts)
        if final_answer:
            save_history(user_id, user_input, final_answer, history)
            threading.Thread(
                target=update_profile_background,
                args=(user_id, user_input, final_answer),
                daemon=True,
            ).start()

        # 5. done 统一由 Orchestrator 发出
        yield emit_event("done")
