import json
import os


BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EXTERNAL_SKILLS_PATH = os.path.join(BASE_DIR, "config", "external_skills.json")
EXTERNAL_MCP_SERVERS_PATH = os.path.join(BASE_DIR, "config", "external_mcp_servers.json")


def load_json_file(path: str, default):
    if not os.path.exists(path):
        return default
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def load_external_mcp_servers() -> dict:
    return load_json_file(EXTERNAL_MCP_SERVERS_PATH, {})
