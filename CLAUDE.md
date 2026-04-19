# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

企业智能知识库问答 Agent 系统。用户通过 Web 界面提问，后端 ReAct Agent 自动决策是否检索知识库、读取记忆，最终流式返回带引用溯源的答案。
本项目目前在windows上运行，使用命令时使用windows命令

## Common Commands

```bash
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
Browser → POST /chat → run_agent_stream()
  → LLM (DeepSeek) + Function Calling
  → [hybrid_search | save_memory | get_memories]
  → SSE 流式返回 {type: tool | sources | text | done}
```

### 核心模块

| 文件 | 职责 |
|------|------|
| `app.py` | FastAPI 入口，ReAct Agent 主循环，评测 API |
| `kb_config.py` | 向量数据库客户端（`get_db_client`）、Embedding 模型（BGE-small-zh）、`search_kb` |
| `faiss_store.py` | FAISS 本地向量库封装，持久化到 `faiss_db/`，支持 insert/delete/search/query |
| `rag_pipeline.py` | `HybridRetriever`（向量+BM25+RRF+Rerank）、上下文压缩、引用溯源、RAGAS 四维评估 |
| `rebuild_kb.py` | 从 `kb_sources.json` 指定的来源增量构建知识库，支持变更检测 |
| `loaders/` | 文档加载器，从本地文件（.md/.txt/.json）读取并标准化为 doc dict |
| `skills/` | Agent 技能系统，内置 general/knowledge/memory 三种技能，支持通过 `external_skills.json` 扩展 |
| `evaluate.py` | 评测数据集定义（`EVAL_DATASET`），独立运行时执行传统 RAG 评测 |

### 向量数据库（FAISS）

- 数据存储在 `faiss_db/{collection_name}/`（`index.faiss` + `docs.pkl`）
- 两个 collection：`company_docs`（知识库）、`user_memory`（长期记忆）
- Embedding 模型：`BAAI/bge-small-zh-v1.5`，维度 512，余弦相似度（IndexFlatIP + L2归一化）
- 删除操作会重建索引（低频操作，可接受）

### 知识库扩展

- **本地文档**：放入 `./docs/`，运行 `rebuild_kb.py`（自动增量，按 content_hash 检测变更）
- **HuggingFace 数据集**：修改 `import_belle.py` 中的 `DATASET_NAME` / `NUM_ROWS`
- **来源配置**：`kb_sources.json` 指定文档目录

### 技能系统

`skills/` 目录下的技能控制 Agent 的 system prompt 和允许使用的工具。外部技能通过 `external_skills.json` + `external_mcp_servers.json` 配置，支持 `mcp_stdio` adapter 调用外部 MCP 服务。

### SSE 事件协议

前端通过 SSE 接收以下事件类型：
- `tool` — 工具调用提示（显示 Agent 正在做什么）
- `sources` — 知识库来源列表（用于前端渲染引用）
- `text` — 流式答案 token
- `done` — 结束

## Environment Variables

| 变量 | 用途 |
|------|------|
| `DEEPSEEK_API_KEY` | DeepSeek API 密钥（必须） |
| `APP_API_KEY` | Web API 鉴权密钥（留空则不鉴权） |
| `HF_ENDPOINT` | HuggingFace 镜像地址（国内推荐 `https://hf-mirror.com`） |
