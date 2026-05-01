from .base import AgentConfig, BaseAgent


class KnowledgeAgent(BaseAgent):
    config = AgentConfig(
        name="kb",
        label="知识库问答",
        description="处理公司制度、流程、规范、报销、假期、部署、绩效等知识库问题。",
        allowed_tools=("hybrid_search",),
        system_prompt=(
            "你是企业知识库问答助理。优先根据检索到的资料回答，"
            "回答应准确、克制，并尽量给出来源依据。"
        ),
    )
