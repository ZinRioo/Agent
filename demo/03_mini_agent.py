"""
Demo 3: 最小可用 Agent
目标：多轮对话 + 工具调用 + 持久记忆，一个真正可交互的 Agent 原型

新增工具：
- 文件读写（让 Agent 能操作本地文件）
- 网络请求（让 Agent 能获取真实数据）
"""
import os
import json
import datetime
import requests
from openai import OpenAI

client = OpenAI(
    api_key=os.environ.get("DEEPSEEK_API_KEY"),
    base_url="https://api.deepseek.com"
)

MODEL = "deepseek-chat"


# ── 工具函数 ──────────────────────────────────────────────

def get_current_time() -> str:
    return datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def calculator(expression: str) -> str:
    try:
        result = eval(expression)
        return str(result)
    except Exception as e:
        return f"计算错误: {e}"


def write_file(filename: str, content: str) -> str:
    """写入文件到当前目录"""
    try:
        filepath = os.path.join(os.path.dirname(__file__), filename)
        with open(filepath, "w", encoding="utf-8") as f:
            f.write(content)
        return f"文件 {filename} 写入成功"
    except Exception as e:
        return f"写入失败: {e}"


def read_file(filename: str) -> str:
    """读取当前目录下的文件"""
    try:
        filepath = os.path.join(os.path.dirname(__file__), filename)
        with open(filepath, "r", encoding="utf-8") as f:
            return f.read()
    except FileNotFoundError:
        return f"文件 {filename} 不存在"
    except Exception as e:
        return f"读取失败: {e}"


def http_get(url: str) -> str:
    """发起 HTTP GET 请求，返回响应内容（前1000字符）"""
    try:
        resp = requests.get(url, timeout=10)
        return resp.text[:1000]
    except Exception as e:
        return f"请求失败: {e}"


# ── 工具定义（告诉模型有哪些工具）────────────────────────

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "get_current_time",
            "description": "获取当前日期和时间",
            "parameters": {"type": "object", "properties": {}, "required": []}
        }
    },
    {
        "type": "function",
        "function": {
            "name": "calculator",
            "description": "计算数学表达式",
            "parameters": {
                "type": "object",
                "properties": {
                    "expression": {"type": "string", "description": "数学表达式，如 '2**10'"}
                },
                "required": ["expression"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "write_file",
            "description": "将内容写入本地文件",
            "parameters": {
                "type": "object",
                "properties": {
                    "filename": {"type": "string", "description": "文件名，如 'note.txt'"},
                    "content": {"type": "string", "description": "要写入的内容"}
                },
                "required": ["filename", "content"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": "读取本地文件内容",
            "parameters": {
                "type": "object",
                "properties": {
                    "filename": {"type": "string", "description": "文件名"}
                },
                "required": ["filename"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "http_get",
            "description": "发起 HTTP GET 请求获取网页或 API 数据",
            "parameters": {
                "type": "object",
                "properties": {
                    "url": {"type": "string", "description": "完整的 URL"}
                },
                "required": ["url"]
            }
        }
    }
]


def execute_tool(name: str, args: dict) -> str:
    tools_map = {
        "get_current_time": lambda a: get_current_time(),
        "calculator":       lambda a: calculator(a["expression"]),
        "write_file":       lambda a: write_file(a["filename"], a["content"]),
        "read_file":        lambda a: read_file(a["filename"]),
        "http_get":         lambda a: http_get(a["url"]),
    }
    fn = tools_map.get(name)
    return fn(args) if fn else f"未知工具: {name}"


# ── Agent 主循环 ──────────────────────────────────────────

def run_agent():
    # 对话历史在整个会话中持久保存
    messages = [
        {
            "role": "system",
            "content": (
                "你是一个实用的助手，可以调用工具来完成任务。"
                "需要查时间、计算、读写文件、访问网络时，主动使用对应工具。"
                "回答简洁，中文交流。"
            )
        }
    ]

    print("Mini Agent 启动（输入 'quit' 退出，'clear' 清空历史）")
    print("可用工具：时间查询 / 计算器 / 文件读写 / HTTP 请求")
    print("=" * 50)

    while True:
        user_input = input("\n你: ").strip()

        if user_input.lower() == "quit":
            print("再见！")
            break
        if user_input.lower() == "clear":
            messages = messages[:1]  # 只保留 system prompt
            print("[历史已清空]")
            continue
        if not user_input:
            continue

        messages.append({"role": "user", "content": user_input})

        # Agent 循环
        while True:
            response = client.chat.completions.create(
                model=MODEL,
                messages=messages,
                tools=TOOLS,
                tool_choice="auto"
            )

            choice = response.choices[0]
            messages.append(choice.message)

            if choice.finish_reason == "tool_calls":
                for tool_call in choice.message.tool_calls:
                    name = tool_call.function.name
                    args = json.loads(tool_call.function.arguments)

                    print(f"  → 调用工具: {name}({args})")
                    result = execute_tool(name, args)
                    print(f"  ← 结果: {result}")

                    messages.append({
                        "role": "tool",
                        "tool_call_id": tool_call.id,
                        "content": result
                    })

            elif choice.finish_reason == "stop":
                print(f"\nAgent: {choice.message.content}")
                break


if __name__ == "__main__":
    run_agent()
