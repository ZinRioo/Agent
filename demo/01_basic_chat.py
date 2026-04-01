"""
Demo 1: 基础对话
目标：理解 LLM API 的请求/响应结构（使用 DeepSeek）
"""
import os
from openai import OpenAI

client = OpenAI(
    api_key=os.environ.get("DEEPSEEK_API_KEY"),
    base_url="https://api.deepseek.com"
)

MODEL = "deepseek-chat"


# 最简单的一次性对话
def simple_chat(user_message: str) -> str:
    response = client.chat.completions.create(
        model=MODEL,
        messages=[
            {"role": "user", "content": user_message}
        ]
    )

    # 打印响应结构，帮助理解
    print(f"[finish_reason]: {response.choices[0].finish_reason}")
    print(f"[input_tokens]:  {response.usage.prompt_tokens}")
    print(f"[output_tokens]: {response.usage.completion_tokens}")
    print()

    return response.choices[0].message.content


# 多轮对话（手动维护历史）
def multi_turn_chat():
    messages = []  # 对话历史，每次都完整发给 API（API 无状态）

    print("多轮对话示例（输入 'quit' 退出）")
    print("-" * 40)

    while True:
        user_input = input("你: ").strip()
        if user_input.lower() == "quit":
            break
        if not user_input:
            continue

        # 添加用户消息到历史
        messages.append({"role": "user", "content": user_input})

        response = client.chat.completions.create(
            model=MODEL,
            messages=[
                {"role": "system", "content": "你是一个简洁的助手，用中文回答。"},
                *messages  # 发送完整历史
            ]
        )

        assistant_reply = response.choices[0].message.content

        # 添加助手回复到历史
        messages.append({"role": "assistant", "content": assistant_reply})

        print(f"DeepSeek: {assistant_reply}")
        print()


if __name__ == "__main__":
    print("=== 单轮对话 ===")
    reply = simple_chat("用一句话解释什么是 API")
    print(f"DeepSeek: {reply}")
    print()

    print("=== 多轮对话 ===")
    multi_turn_chat()
