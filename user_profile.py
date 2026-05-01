"""用户画像：从对话中提取用户个人信息，后台合并写入画像。"""
import os
from openai import OpenAI
from kb_config import get_db_client, get_user_profile, save_user_profile

_llm = OpenAI(
    api_key=os.environ.get("DEEPSEEK_API_KEY"),
    base_url="https://api.deepseek.com",
)
_db_client = get_db_client()


def _extract_user_info(conversation_text: str) -> str:
    """LLM call①：从对话中提取用户个人信息，无则返回空字符串。"""
    resp = _llm.chat.completions.create(
        model="deepseek-chat",
        messages=[
            {
                "role": "system",
                "content": (
                    "从以下对话中提取用户的个人信息（职业、技能、偏好、背景等）。\n"
                    "只提取明确表达的事实，不要推断。\n"
                    "如果没有任何用户个人信息，只输出：无\n"
                    "否则用简洁的中文句子描述提取到的信息。"
                ),
            },
            {"role": "user", "content": conversation_text},
        ],
        max_tokens=100,
        temperature=0.0,
    )
    result = resp.choices[0].message.content.strip()
    return "" if result == "无" else result


def _merge_profile(existing: str, new_info: str) -> str:
    """LLM call②：将新信息与现有画像合并，返回更新后的完整画像。"""
    resp = _llm.chat.completions.create(
        model="deepseek-chat",
        messages=[
            {
                "role": "system",
                "content": (
                    "将新信息合并到现有用户画像中，输出更新后的完整画像。\n"
                    "保留现有信息，用新信息覆盖冲突字段，去除重复内容。\n"
                    "只输出画像文本，不要解释。"
                ),
            },
            {
                "role": "user",
                "content": f"现有画像：{existing}\n\n新信息：{new_info}",
            },
        ],
        max_tokens=200,
        temperature=0.0,
    )
    return resp.choices[0].message.content.strip()


def update_profile_background(user_id: str, user_input: str, final_answer: str):
    """后台线程目标：提取本轮对话中的用户信息，merge 写入用户画像。"""
    try:
        conversation_text = f"用户：{user_input}\nAI：{final_answer}"
        new_info = _extract_user_info(conversation_text)
        if not new_info:
            return
        existing = get_user_profile(_db_client, user_id)
        merged = _merge_profile(existing, new_info) if existing else new_info
        save_user_profile(_db_client, user_id, merged)
    except Exception:
        pass  # 画像更新失败不影响主流程
