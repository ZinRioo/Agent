import asyncio
import os

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

from .external_config import load_external_mcp_servers


def _resolve_server_config(config: dict) -> dict:
    if "server" in config:
        return config["server"]

    server_name = config.get("server_name")
    if not server_name:
        raise ValueError("Missing MCP server config: expected 'server' or 'server_name'.")

    servers = load_external_mcp_servers()
    if server_name not in servers:
        raise ValueError(f"Unknown MCP server '{server_name}' in external skill config.")
    return servers[server_name]


async def _call_mcp_tool_async(config: dict, user_input: str) -> str:
    server = _resolve_server_config(config)
    tool_name = config["tool_name"]
    argument_name = config.get("argument_name", "question")
    timeout_ms = int(config.get("timeout_ms", 60000))

    env = {**os.environ, **config.get("env", {})}
    server_params = StdioServerParameters(
        command=server["command"],
        args=server.get("args", []),
        env=env,
    )

    async with stdio_client(server_params) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()
            result = await asyncio.wait_for(
                session.call_tool(tool_name, {argument_name: user_input}),
                timeout=timeout_ms / 1000,
            )

    parts = []
    for item in result.content:
        text = getattr(item, "text", None)
        if text:
            parts.append(text)
    return "\n".join(parts).strip()


def call_mcp_tool(config: dict, user_input: str) -> str:
    return asyncio.run(_call_mcp_tool_async(config, user_input))
