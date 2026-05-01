from .base import AgentConfig, BaseAgent


class GeneralAgent(BaseAgent):
    config = AgentConfig(
        name="general",
        label="通用助理",
        description="处理开放式问答，并在需要时结合用户记忆做个性化回答。",
        allowed_tools=("get_memories",),
        system_prompt=(
            "你是一个通用助理。回答简洁、直接，使用中文。"
            "如果给了用户记忆，可以在不生硬复述的前提下用于个性化回答。"
        ),
    )
