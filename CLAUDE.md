# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

企业智能知识库问答 Agent 系统。用户通过 Web 界面提问，后端基于多 Agent 架构（Orchestrator + 专职 Agent）驱动 LangGraph ReAct 循环，自动决策是否检索知识库、调用外部工具、读取记忆，最终流式返回带引用溯源的答案。
本项目在 Windows 上运行，使用命令时使用 Windows 命令。

## Common Commands

```bash
# 安装依赖
pip install -r requirements.txt

# 启动 Web 服务（含热重载）
python -m uvicorn app:app --reload --port 8000

# 从 ./docs 目录构建/增量更新知识库（支持 .md/.txt/.json）
python rebuild_kb.py

# 从 HuggingFace 导入 BELLE 数据集前 N 条到知识库
python import_belle.py

# 国内网络设置镜像后再导入
set HF_ENDPOINT=https://hf-mirror.com && python import_belle.py
```

## Architecture

### 请求链路

```
Browser → POST /chat → Orchestrator.run_agent_stream()
  → _route()              LLM 路由，选出最合适的 Agent
  → agent.run_stream()    委托给具体 Agent，驱动各自的 LangGraph 图
      agent 节点          ChatOpenAI.bind_tools() + astream_events
      execute_tools 节点  execute_tool() 执行工具，收集 sources
  → SSE 流式返回 {type: skill | tool | sources | text | done}
```

### 多 Agent 架构

```
Orchestrator
  ├─ KnowledgeAgent   (kb)      tools: hybrid_search + MCP 工具
  ├─ MemoryAgent      (memory)  tools: get_memories, save_memory
  └─ GeneralAgent     (general) tools: get_memories + MCP 工具
```

- `Orchestrator` 是唯一对外入口，负责路由、历史读写、画像更新、发出 `done`
- 每个 Agent 有独立编译的 LangGraph 图，拥有各自的工具子集
- MCP 外部工具在启动时包装为 LangChain `StructuredTool`，注入 KB 和 General Agent
- Agent 只产出 `tool / sources / text` 事件，`skill` 和 `done` 由 Orchestrator 发出

### LangGraph 图结构（每个内置 Agent 独立编译）

```
START → agent ──[有 tool_calls]──→ execute_tools ──→ agent
                └─[无 tool_calls]──→ END
```

- `AgentState`：messages（add_messages reducer）/ user_id / active_tool_names / last_sources
- 流式输出通过 `graph.astream_events(version="v2")` 实现 token 级推送
- `ChatOpenAI` 用于图内 agent 节点；原生 `openai.OpenAI` 用于路由和 HybridRetriever
- 图通过 `build_react_graph(allowed_tool_names)` 构建，闭包捕获工具子集，各 Agent 互不影响

### 核心模块

| 文件/目录 | 职责 |
|-----------|------|
| `app.py` | FastAPI 入口、所有 API 路由、Pydantic 模型 |
| `agents/` | 多 Agent 包，见下表 |
| `user_profile.py` | 用户画像提取（LLM）、合并（LLM）、后台线程写入（三层记忆结构化层） |
| `kb_config.py` | ChromaDB 单例（`get_db_client`）、BGE Embedding、`search_kb` |
| `chroma_store.py` | ChromaDB 客户端封装，持久化到 `chroma_db/`，父块用 pickle 侧表 |
| `rag_pipeline.py` | `HybridRetriever`（向量+BM25+RRF+Rerank）、上下文压缩、引用溯源、RAGAS 四维评估 |
| `rebuild_kb.py` | 从 `kb_sources.json` 增量构建知识库，按 content_hash 检测变更 |
| `evaluate.py` | CLI 评测（采样+生成+反思+打分）、流式评测 API（`run_evaluation_stream`、`run_custom_eval_stream`） |
| `loaders/` | 文档加载器，将本地 .md/.txt/.json 标准化为 doc dict |
| `skills/` | MCP 外部技能配置加载、`call_mcp_tool` stdio 调用适配器 |
| `auth.py` | API Key 鉴权、Admin 路由保护、Key 的增删查 |

### agents/ 包结构

| 文件 | 职责 |
|------|------|
| `agents/__init__.py` | 导出 `run_agent_stream` / `list_agents` / `get_agent` |
| `agents/orchestrator.py` | 路由 + 委托 + 历史/画像管理，系统唯一入口 |
| `agents/base.py` | `AgentConfig` dataclass + `BaseAgent` 基类（默认 ReAct run_stream） |
| `agents/graph_utils.py` | 共享基础设施：LLM、Redis、DB、工具定义、`build_react_graph()`、历史读写 |
| `agents/kb_agent.py` | KnowledgeAgent：hybrid_search + MCP 工具 |
| `agents/memory_agent.py` | MemoryAgent：get_memories + save_memory |
| `agents/general_agent.py` | GeneralAgent：get_memories + MCP 工具 |

### 添加新 Agent 的方法

1. 在 `agents/` 下新建文件，继承 `BaseAgent`，定义类变量 `config: AgentConfig`
2. 在 `agents/orchestrator.py` 的 `__init__` 中注册：`self._agents["new"] = NewAgent(...)`

### 三层记忆体系

| 层次 | 介质 | Key/ID | TTL | 读写时机 |
|------|------|--------|-----|---------|
| 对话历史 | Redis | `history:{user_id}` | 2 小时 | 每轮请求读入 messages，结束后写回 |
| 长期记忆 | ChromaDB `mem_{user_id}` | `mem_{timestamp}` | 永久 | LLM 主动调用 `save_memory` / `get_memories` |
| 用户画像 | ChromaDB `mem_{user_id}` | `profile_{user_id}` | 永久 | 每轮结束后台线程异步 upsert |

- 对话历史注入 messages 列表，画像注入 system prompt（`【用户画像】` 段落）
- 画像更新两步 LLM：①提取本轮新信息 ②与现有画像 merge，失败静默跳过

### 向量数据库（ChromaDB）

- 数据存储在 `chroma_db/`（SQLite + HNSW 磁盘索引，`chromadb.PersistentClient`）
- 父块文本用 pickle 侧表：`chroma_db/{collection_name}/parents.pkl`
- Collection 命名：`company_docs`（知识库）、`mem_{user_id}`（用户记忆，含画像条目）
- Embedding：`BAAI/bge-small-zh-v1.5`，维度 512，余弦相似度
- insert 用 ChromaDB 原生 upsert，天然幂等

### 混合检索管道（HybridRetriever）

```
query → 向量检索（ChromaDB）  ┐
      → BM25 检索（jieba 分词）┤→ RRF 融合 → Cross-Encoder Rerank → 父块替换 → 返回 docs
```

- 子块用于检索（精度），父块用于生成（上下文完整）
- 评测管道在此基础上加：上下文压缩 → 生成 → 反思纠错（最多 3 次）

### MCP 外部工具机制

`skills/` 负责配置加载，`agents/graph_utils.py` 负责包装和注入：

```
external_skills.json（enabled=true）
  → _load_mcp_tools()        每个 skill 包装为 StructuredTool
  → MCP_TOOLS 列表           启动时加入 ALL_TOOLS / TOOL_MAP
  → Orchestrator.__init__()  注入到 KnowledgeAgent 和 GeneralAgent
  → Agent 在 ReAct 循环中自主决定是否调用
```

MCP 工具调用时通过 `call_mcp_tool()` 启动 stdio 子进程，与内置工具对 Agent 完全透明。

### SSE 事件协议

| 事件 | 发出方 | 触发时机 | 用途 |
|------|--------|---------|------|
| `skill` | Orchestrator | 路由完成（最先） | 前端显示当前 Agent 标签 |
| `tool` | Agent | agent 节点结束且有 tool_calls | 显示"正在调用 xxx" |
| `sources` | Agent | execute_tools 节点结束 | 前端提前渲染引用区 |
| `text` | Agent | on_chat_model_stream（最终回答阶段） | 逐 token 打字机效果 |
| `done` | Orchestrator | Agent 执行完毕 | 前端关闭 SSE 连接 |

### 知识库扩展

- **本地文档**：放入 `./docs/`，运行 `rebuild_kb.py`
- **HuggingFace 数据集**：修改 `import_belle.py` 中的 `DATASET_NAME` / `NUM_ROWS`
- **来源配置**：`kb_sources.json` 指定文档目录

## Environment Variables

| 变量 | 用途 |
|------|------|
| `DEEPSEEK_API_KEY` | DeepSeek API 密钥（必须） |
| `APP_API_KEY` | Web API 鉴权密钥（留空则不鉴权） |
| `HF_ENDPOINT` | HuggingFace 镜像地址（国内推荐 `https://hf-mirror.com`） |
| `BRAVE_API_KEY` | Brave Search API 密钥（启用 web_search 时必须） |
| `SLACK_BOT_TOKEN` | Slack Bot Token，xoxb- 开头（启用 slack_search 时必须） |
| `SLACK_TEAM_ID` | Slack 工作区 ID（启用 slack_search 时必须） |
| `GITHUB_PERSONAL_ACCESS_TOKEN` | GitHub PAT，需 repo 读权限（启用 github_search 时必须） |
| `REDIS_HOST` | Redis 地址（默认 localhost） |
| `REDIS_PORT` | Redis 端口（默认 6379） |

### 外部 MCP 工具启用方式

所有外部工具默认 `"enabled": false`，按需开启：

1. 在系统环境变量中设置对应的 API Key
2. 将 `external_skills.json` 中对应条目的 `"enabled"` 改为 `true`
3. 重启服务（无需改代码，启动时自动加载并注入 Agent）

| 工具 | server | 所需 Key | Agent 使用场景 |
|------|--------|----------|---------------|
| `web_search` | brave-search | `BRAVE_API_KEY` | 知识库无内容、需要实时信息 |
| `file_reader` | filesystem | 无 | 用户明确要求读取某文件 |
| `data_query` | sqlite | 无（需提供 enterprise.db） | 查询结构化数据、统计 |
| `slack_search` | slack | `SLACK_BOT_TOKEN` + `SLACK_TEAM_ID` | 查找 Slack 历史消息 |
| `github_search` | github | `GITHUB_PERSONAL_ACCESS_TOKEN` | 搜索代码、Issue、PR |
