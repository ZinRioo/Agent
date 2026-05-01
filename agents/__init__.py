"""
agents 包：多 Agent 架构的公共入口。

对外暴露：
  run_agent_stream(user_input, user_id)  — 流式 SSE 生成器
  list_agents()                          — 返回所有已注册 Agent 列表
  get_agent(name)                        — 按 name 获取 Agent
"""
from .orchestrator import Orchestrator

_orchestrator = Orchestrator()

run_agent_stream = _orchestrator.run_agent_stream
list_agents      = _orchestrator.list_agents
get_agent        = _orchestrator.get_agent

__all__ = ["run_agent_stream", "list_agents", "get_agent"]
