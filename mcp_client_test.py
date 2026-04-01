"""
MCP 客户端测试
模拟外部客户端（如 Cursor）调用你的 MCP Server
"""
import asyncio
import os
import sys
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client


async def test():
    # 启动 MCP Server 子进程
    server_params = StdioServerParameters(
        command=sys.executable,          # 当前 Python
        args=["mcp_server.py"],
        env={**os.environ}               # 传递环境变量（含 DEEPSEEK_API_KEY）
    )

    print("连接 MCP Server...")
    async with stdio_client(server_params) as (read, write):
        async with ClientSession(read, write) as session:

            # 1. 初始化连接
            await session.initialize()
            print("连接成功！\n")

            # 2. 列出所有可用工具
            tools = await session.list_tools()
            print("可用工具：")
            for tool in tools.tools:
                print(f"  - {tool.name}: {tool.description[:40]}...")
            print()

            # 3. 测试 search_kb
            print("=" * 40)
            print("测试 search_kb：查询报销政策")
            result = await session.call_tool(
                "search_kb",
                {"query": "出差住宿费标准"}
            )
            print(result.content[0].text[:200])

            # 4. 测试 save_memory
            print("\n" + "=" * 40)
            print("测试 save_memory：保存用户信息")
            result = await session.call_tool(
                "save_memory",
                {"content": "用户是一名Python开发工程师，正在学习MCP协议"}
            )
            print(result.content[0].text)

            # 5. 测试 get_memories
            print("\n" + "=" * 40)
            print("测试 get_memories：检索记忆")
            result = await session.call_tool(
                "get_memories",
                {"query": "工程师技术栈"}
            )
            print(result.content[0].text)

            # 6. 测试 ask_agent（最智能，含反思）
            print("\n" + "=" * 40)
            print("测试 ask_agent：代码覆盖率（之前失败的问题）")
            result = await session.call_tool(
                "ask_agent",
                {"question": "代码单元测试覆盖率要求是多少？"}
            )
            print(result.content[0].text)

            print("\n所有工具测试完成！")


if __name__ == "__main__":
    asyncio.run(test())
