from .base import AgentConfig, BaseAgent


class MemoryAgent(BaseAgent):
    config = AgentConfig(
        name="memory",
        label="记忆管理",
        description="处理用户个人信息、偏好、跨会话记忆查询和保存。",
        allowed_tools=("get_memories", "save_memory"),
        system_prompt=(
            "你负责管理用户长期记忆。"
            "如果用户在提供稳定的个人信息、偏好、计划或约定事项，先提炼核心内容再保存。"
            "如果用户是在追问之前说过的内容，则优先基于已保存的记忆回答。"
        ),
    )
