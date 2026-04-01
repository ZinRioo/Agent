"""
Demo 2: Tool Use（工具调用）
目标：理解 Agent 的核心循环 —— 模型决定调用哪个工具，你来执行，再把结果喂给模型

循环结构：
  用户提问
    → 模型返回 tool_calls（我需要调用这个函数）
    → 你执行函数
    → 把结果发回模型
    → 模型返回最终回答
"""
import os
import json
import datetime
from openai import OpenAI

client = OpenAI(
    api_key=os.environ.get("DEEPSEEK_API_KEY"),
    base_url="https://api.deepseek.com"
)

MODEL = "deepseek-chat"


# ── 第一步：定义你的工具函数 ──────────────────────────────
def get_current_time() -> str:
    """获取当前时间"""
    now = datetime.datetime.now()
    return now.strftime("%Y-%m-%d %H:%M:%S")


def calculator(expression: str) -> str:
    """计算数学表达式"""
    try:
        result = eval(expression)  # 演示用，生产环境别用 eval
        return str(result)
    except Exception as e:
        return f"计算错误: {e}"


def get_weather(city: str) -> str:
    """模拟获取天气（真实场景这里会调用天气 API）"""
    fake_data = {
        "北京": "晴天，25°C",
        "上海": "多云，22°C",
        "广州": "小雨，28°C",
    }
    return fake_data.get(city, f"{city}：暂无数据")


# ── 第二步：告诉模型有哪些工具（JSON Schema 格式）─────────
TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "get_current_time",
            "description": "获取当前日期和时间",
            "parameters": {
                "type": "object",
                "properties": {},
                "required": []
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "calculator",
            "description": "计算数学表达式，如加减乘除、幂运算等",
            "parameters": {
                "type": "object",
                "properties": {
                    "expression": {
                        "type": "string",
                        "description": "数学表达式，例如 '2 ** 10' 或 '(3 + 5) * 2'"
                    }
                },
                "required": ["expression"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "查询指定城市的天气",
            "parameters": {
                "type": "object",
                "properties": {
                    "city": {
                        "type": "string",
                        "description": "城市名称，如 '北京'"
                    }
                },
                "required": ["city"]
            }
        }
    }
]


# ── 第三步：工具分发函数 ──────────────────────────────────
def execute_tool(name: str, args: dict) -> str:
    """根据工具名称执行对应函数"""
    if name == "get_current_time":
        return get_current_time()
    elif name == "calculator":
        return calculator(args["expression"])
    elif name == "get_weather":
        return get_weather(args["city"])
    else:
        return f"未知工具: {name}"


# ── 第四步：Agent 循环 ────────────────────────────────────
def agent_chat(user_message: str):
    print(f"用户: {user_message}")
    print("-" * 40)

    messages = [{"role": "user", "content": user_message}]

    # Agent 循环：一直跑到模型不再调用工具为止
    while True:
        response = client.chat.completions.create(
            model=MODEL,
            messages=messages,
            tools=TOOLS,
            tool_choice="auto"  # 让模型自己决定要不要调用工具
        )

        choice = response.choices[0]
        messages.append(choice.message)  # 把助手的回复加入历史

        # 如果模型决定调用工具
        if choice.finish_reason == "tool_calls":
            for tool_call in choice.message.tool_calls:
                name = tool_call.function.name
                args = json.loads(tool_call.function.arguments)

                print(f"[调用工具] {name}({args})")
                result = execute_tool(name, args)
                print(f"[工具结果] {result}")

                # 把工具结果发回给模型
                messages.append({
                    "role": "tool",
                    "tool_call_id": tool_call.id,
                    "content": result
                })

        # 模型返回最终答案，退出循环
        elif choice.finish_reason == "stop":
            print(f"\nDeepSeek: {choice.message.content}")
            break


# ── 测试 ─────────────────────────────────────────────────
if __name__ == "__main__":
    print("=" * 50)
    agent_chat("现在几点了？")

    print("\n" + "=" * 50)
    agent_chat("2的32次方是多少？")

    print("\n" + "=" * 50)
    agent_chat("北京和上海今天天气怎么样？")

    print("\n" + "=" * 50)
    agent_chat("你好，今天天气好吗")  # 这个不需要工具，模型直接回答
