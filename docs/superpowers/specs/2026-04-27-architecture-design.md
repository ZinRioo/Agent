# 企业智能知识库问答 Agent 系统 — 架构设计文档

**版本**：2026-04-27
**受众**：技术评审 / 架构师
**范围**：系统全模块设计决策与权衡分析

---

## 1. 系统概述

### 1.1 定位与目标

企业内部智能问答 Agent，面向员工提供基于公司知识库的精准问答服务。核心约束：

- **可信性**：答案必须有知识库来源依据，禁止 LLM 自由发挥
- **溯源性**：每条回答附带 `[1][2]` 编号引用，可追溯到原始文档片段
- **实时性**：流式 SSE 输出，用户无需等待完整答案生成完毕
- **可扩展性**：通过技能系统支持多场景路由，通过 MCP 协议对接外部服务

### 1.2 整体架构

```
┌─────────────────────────────────────────────────────┐
│                     Browser / Client                 │
└───────────────────┬─────────────────────────────────┘
                    │ POST /chat  (SSE)
                    ▼
┌─────────────────────────────────────────────────────┐
│              FastAPI  (app.py)                       │
│  ┌────────────┐  ┌──────────────┐  ┌─────────────┐  │
│  │  Auth      │  │ Skill Router │  │  ReAct Loop │  │
│  │ (api_keys) │  │ (LLM-based)  │  │  (6 steps)  │  │
│  └────────────┘  └──────────────┘  └──────┬──────┘  │
└──────────────────────────────────────────┼──────────┘
                                           │ tool calls
              ┌──────────────────────────┬─┴─────────────────┐
              ▼                          ▼                    ▼
┌─────────────────────┐   ┌───────────────────────┐  ┌──────────────┐
│   HybridRetriever   │   │   Memory (FAISS/Chroma)│  │  MCP Adapter │
│  (rag_pipeline.py)  │   │   per-user collection  │  │  (external)  │
│  Vector+BM25+Rerank │   └───────────────────────┘  └──────────────┘
└──────────┬──────────┘
           │
           ▼
┌─────────────────────┐
│   ChromaDB          │
│   company_docs      │
│   (child chunks)    │
│   parents.pkl       │
│   (parent chunks)   │
└─────────────────────┘
```

### 1.3 请求链路一览

```
Browser
  → POST /chat (X-API-Key)
  → require_auth()            # 鉴权，提取 user_id
  → _route_skill()            # LLM 选技能（general / kb / external）
  → run_agent_stream()        # ReAct 主循环（最多 6 步）
      → LLM (deepseek-chat, stream=True, tools=active_tools)
      → [hybrid_search]       # 向量+BM25+RRF+Rerank
      → [save_memory]         # 写入 mem_{user_id} collection
      → [get_memories]        # 读取 mem_{user_id} collection
  → SSE 事件流：skill / tool / sources / text / done
```

---

## 2. Agent 主循环（app.py）

### 2.1 ReAct 循环实现

系统采用 **ReAct（Reasoning + Acting）** 范式驱动 Agent 决策。每轮循环：

1. **Thought**：带 `tools` 参数流式调用 LLM，收集 `delta.content`（文本推理）和 `delta.tool_calls`（工具调用意图）
2. **Action**：解析 tool_call slots，拼接流式 delta 的分段 arguments，构造完整工具调用
3. **Observation**：执行工具，将结果以 `role=tool` 追加到 messages
4. 重复，直到 LLM 不再发出 tool_calls（输出最终答案）

**最大步数限制**为 6 步，防止无限循环消耗 API 配额。

工具调用 delta 的拼接逻辑以 `index` 为 key 分槽缓冲，支持同一轮并行多工具调用：

```python
tool_call_slots: dict[int, dict] = {}   # index -> {id, name, arguments}
for tc in delta.tool_calls:
    slot = tool_call_slots.setdefault(tc.index, {"id": "", "name": "", "arguments": ""})
    if tc.id:       slot["id"] = tc.id
    if tc.function.name:      slot["name"] += tc.function.name
    if tc.function.arguments: slot["arguments"] += tc.function.arguments
```

### 2.2 流式 SSE 协议

前端通过 `text/event-stream` 接收以下有序事件：

| 事件类型  | 时机                              | payload 关键字段              |
|-----------|-----------------------------------|-------------------------------|
| `skill`   | 路由完成后立即发出                | `name`, `label`               |
| `tool`    | 每次工具调用前                    | `content`（工具名+参数提示）  |
| `sources` | hybrid_search 完成、LLM 回答前   | `sources[]`（引用列表）       |
| `text`    | LLM 生成每个 token                | `content`                     |
| `done`    | 整个 Agent 循环结束               | —                             |

`sources` 早于 `text` 发出，确保前端能在答案渲染前展示引用来源面板。

### 2.3 工具注册机制（@tool 装饰器）

`@tool` 装饰器从函数签名和 docstring **自动生成 OpenAI Function Calling Schema**，避免手写 JSON Schema 与实现脱节：

- 类型映射：`str→string`, `int→integer`, `float→number`, `bool→boolean`, `list→array`, `dict→object`
- 无默认值的参数自动进入 `required` 列表
- 注册到全局 `TOOLS`（供 LLM 决策）和 `TOOL_REGISTRY`（供执行调用）

技能系统通过 `allowed_tools` 白名单在运行时过滤 `active_tools`，实现**工具权限隔离**（见第 5 节）。

### 2.4 对话历史（Redis）

多轮对话历史存储在 Redis，key 为 `history:{user_id}`：

- 保留最近 **10 轮**（20 条 messages）
- TTL **2 小时**无操作自动过期
- Redis 不可用时静默降级为无历史（不影响单轮问答）

历史仅在 LLM 输出最终答案（`final_answer` 非空）时写回，避免中间工具调用过程污染历史。

### 2.5 设计权衡

| 决策 | 选择 | 放弃的替代方案 | 理由 |
|------|------|---------------|------|
| Agent 范式 | ReAct（工具循环） | Chain-of-Thought 纯推理 | 工具调用可验证、可审计，避免 LLM 幻觉 |
| 流式输出 | SSE | WebSocket | SSE 单向、无状态，实现更简单；问答场景无需双向实时通信 |
| 历史存储 | Redis | 数据库 / 内存 | TTL 自动清理，进程重启不丢失，水平扩展友好 |
| 步数上限 | 6 步硬限制 | 动态判断 | 防止异常循环，成本可控 |

---

## 3. RAG 流水线（rag_pipeline.py）

### 3.1 索引：父子双层分块策略

针对企业文档长短不一的特点，采用**自适应双层分块**：

```
短文档（≤300字）→ 整条作为单一子块，不切分
长文档（>300字）→ 先切父块（400字，overlap=50）
                    → 再把每个父块切子块（150字，overlap=20）
```

- **子块**（child chunks）：用于向量检索，粒度细，精度高
- **父块**（parent chunks）：仅用于生成阶段，提供完整上下文，不参与向量索引

检索命中子块后，系统自动用对应父块的文本替换 `doc['text']`，送入 LLM 生成（`_enrich_with_parent`）。这解决了"检索精度 vs 生成上下文完整性"的矛盾。

分块在自然标点（`。；，`）处截断，避免在语义单元中间切断。

### 3.2 检索：BM25 + 向量 + Query Rewriting + RRF 融合

混合检索的完整流程：

```
原始 query
    │
    ├── Query Rewriting（LLM 生成 2-3 个关键词串）
    │       ↓
    │   [原始query, 关键词1, 关键词2, ...]
    │
    ├── 向量检索（BGE-small-zh，余弦相似度）× 每个query变体
    │
    └── BM25 检索（jieba分词，Okapi BM25，k1=1.5, b=0.75）× 每个query变体
            ↓
        去重合并
            ↓
        RRF 融合（score = 0.7/rank_vec + 0.3/rank_bm25）
            ↓
        Cross-Encoder Rerank（BAAI/bge-reranker-base）
            ↓
        父块上下文补全
```

**Query Rewriting**：将自然语言问句改写为多个短关键词串，扩大召回覆盖面。失败时（LLM 超时/异常）静默退化为仅用原始 query。

**RRF（Reciprocal Rank Fusion）**：无需调参的融合算法，公式为：
```
score(d) = alpha/(k+rank_vec) + (1-alpha)/(k+rank_bm25)
```
默认 `alpha=0.7`（向量权重），`k=60`（标准 RRF 常数）。

**BM25**：纯 Python 实现（无外部依赖），对全量文档 in-memory 计算。适合企业知识库规模（数百至数千文档）；超大规模时需替换为 Elasticsearch。

### 3.3 精排：Cross-Encoder Rerank

RRF 融合后取 top-K（默认 8），再用 Cross-Encoder（`BAAI/bge-reranker-base`，~270MB）精排取 top-N（默认 5）。

Cross-Encoder 以 (query, doc) 对作为输入，直接输出相关性分数，精度显著高于双塔模型的余弦相似度。权重文件进程内单例缓存，避免重复加载。

### 3.4 生成：上下文压缩 + 引用溯源

**上下文压缩**（`compress_context`）：
1. 将 top-N 文档带 `[N]` 编号拼接，交给 LLM 提取与问题直接相关的句子
2. 丢弃无关内容，减少后续生成的输入 token
3. 从压缩结果提取被引用的编号，构建 `sources` 列表
4. 降级策略：若 LLM 未输出任何引用编号，保留全量上下文

**引用溯源**（`build_cited_prompt`）：
- System prompt 要求 LLM 在句尾标注 `[N]` 编号
- Agent 主循环在发出 `sources` 事件后发出 `text` 事件，前端可渲染对应引用

### 3.5 设计权衡

| 决策 | 选择 | 放弃的替代方案 | 理由 |
|------|------|---------------|------|
| 分块策略 | 父子双层 | 固定大小单层 | 检索精度与生成上下文完整性兼顾 |
| 检索融合 | RRF | 加权线性融合 | RRF 对异常高分不敏感，无需调参 |
| BM25 实现 | 纯 Python | Elasticsearch | 部署零依赖，企业文档规模完全足够 |
| Query Rewriting | LLM 改写 | 同义词扩展 | 中文问句语义理解更准确；失败有降级 |
| Reranker | Cross-Encoder | 无精排 | 精排显著提升 top-3 精度，推理延迟可接受（<1s） |

---

## 4. 向量数据库（chroma_store.py / kb_config.py）

### 4.1 ChromaDB 选型及持久化结构

当前使用 **ChromaDB PersistentClient**，底层为 SQLite + HNSW 磁盘索引：

```
chroma_db/
├── chroma.sqlite3          # ChromaDB 元数据
├── <uuid>/                 # HNSW 索引文件
├── company_docs/
│   └── parents.pkl         # 父块侧表（pickle）
└── mem_{user_id}/
    └── parents.pkl         # 用户记忆父块（通常为空）
```

ChromaDB 使用**余弦相似度空间**（`hnsw:space=cosine`）。返回的距离值 ∈ [0, 2]（0=完全相似），`ChromaClient.search` 将其转为 `score = 1 - distance`，与旧 FAISS IndexFlatIP 语义对齐，上层代码无需修改。

### 4.2 父块侧表设计（parents.pkl）

父块不参与向量检索，因此不存入 ChromaDB，而是用 pickle 文件作为侧表：

- `insert_parents(name, parents)`：追加写入，键为 `parent_id`
- `get_parents(name, ids)`：按 id 批量读取
- `delete_parents_by_doc_id(name, doc_ids)`：按 doc_id 批量删除（增量更新时使用）

选择 pickle 而非 SQLite 独立文件的理由：父块访问模式为"按 id 精确查找"，dict 结构完全满足，无需 SQL 查询能力。

### 4.3 Embedding 模型（BGE-small-zh）

使用 `BAAI/bge-small-zh-v1.5`（sentence-transformers），维度 512，L2 归一化后做余弦检索：

- 模型大小约 ~95MB，CPU 可运行，GPU 可加速
- `HF_HUB_OFFLINE=1`：优先使用本地缓存，避免启动时联网检查
- 全局单例（`_model`），延迟初始化

### 4.4 Collection 设计

| Collection 名 | 用途 | 创建时机 |
|---------------|------|---------|
| `company_docs` | 公司知识库子块 | `rebuild_kb.py` 首次运行 |
| `mem_{user_id}` | 用户长期记忆 | 首次调用 `save_memory` 或 `get_memories` 时懒创建 |

`user_id` 只允许字母、数字、下划线和连字符（正则校验），保证 collection 名称合法。

### 4.5 设计权衡

| 决策 | 选择 | 放弃的替代方案 | 理由 |
|------|------|---------------|------|
| 向量库 | ChromaDB | FAISS（旧版） | ChromaDB 自带持久化和 HNSW，FAISS 需手动管理序列化 |
| 父块存储 | pickle 侧表 | 单独 ChromaDB collection | 父块无向量，存向量库浪费空间；pickle 访问更简单 |
| Embedding 维度 | 512 | 768（bge-base） | base 模型 3x 大，检索质量提升有限，small 已满足中文企业文档 |
| 用户记忆隔离 | per-user collection | 单表+user_id 过滤 | collection 级隔离安全边界更清晰，无跨用户数据泄漏风险 |

---

## 5. 技能系统（skills/）

### 5.1 Skill 数据结构

```python
@dataclass(frozen=True)
class Skill:
    name: str               # 路由 key
    label: str              # 前端展示名
    description: str        # 供 LLM 路由决策使用
    allowed_tools: tuple    # 工具权限白名单
    system_prompt: str      # 注入 messages[0] 的系统提示
    source: str             # "builtin" | "external"
    adapter: str | None     # None | "mcp_stdio"
    adapter_config: dict    # MCP 适配器配置
```

`frozen=True` 使 Skill 不可变，可安全在多请求间共享（无状态）。

### 5.2 三种内置技能

| 技能名 | label | 允许工具 | 适用场景 |
|--------|-------|---------|---------|
| `general` | 通用助理 | `get_memories` | 开放式问答、闲聊 |
| `kb` | 知识库问答 | `hybrid_search` | 公司制度、流程、规范等结构化知识 |
| `memory` | 个人记忆 | `save_memory`, `get_memories` | 记忆管理 |

工具权限通过 `allowed_tools` 白名单在 `run_agent_stream` 中过滤 `active_tools`，LLM 只能看到当前技能被授权的工具，无法跨权限调用。

### 5.3 LLM 路由机制

```
用户输入
  → list_skills()    # 获取所有技能的 name + description
  → LLM（deepseek-chat, max_tokens=20, temperature=0）
  → 解析返回的技能 name
  → 失败/未知 → 降级到 general
```

路由 LLM 调用极轻量（max_tokens=20），延迟可忽略。只有一个技能时跳过路由，直接使用唯一技能。

### 5.4 外部技能扩展（external_skills.json + MCP）

外部技能通过 `external_skills.json` 配置，`enabled: false` 可随时停用。当技能 `adapter == "mcp_stdio"` 时，Agent 主循环**跳过 ReAct 循环**，直接调用 `call_mcp_tool` 并将结果以 `text` 事件返回：

```
外部技能请求
  → emit skill event
  → call_mcp_tool(adapter_config, user_input)   # stdio 调用外部 MCP 服务
  → emit text event（结果）
  → emit done
```

这使外部 Agent / 第三方业务系统可以透明接入，无需改动核心代码。

### 5.5 设计权衡

| 决策 | 选择 | 放弃的替代方案 | 理由 |
|------|------|---------------|------|
| 路由方式 | LLM 语义路由 | 关键词规则 | 中文语义多样，规则难以穷举 |
| 工具隔离 | allowed_tools 白名单 | 无隔离 | 防止技能越权（如 general 误调 hybrid_search） |
| 外部扩展协议 | MCP stdio | HTTP webhook | MCP 标准化、进程隔离，适合本地工具集成 |
| 技能配置 | JSON 文件 | 数据库 | 轻量，版本控制友好，无需运行时 DB |

---

## 6. 鉴权与多用户（auth.py）

### 6.1 API Key 机制

所有 API 端点通过 `X-API-Key` header 鉴权。Key 格式：`sk-<32字节 URL-safe base64>`。

存储结构（`api_keys.json`）：
```json
{
  "sk-xxxxx": {
    "user_id": "alice",
    "role": "admin",
    "created_at": "2026-04-27T..."
  }
}
```

写入采用原子操作（先写 `.tmp`，再 `os.replace`），避免并发写入损坏文件。

**首次启动**：若 `api_keys.json` 不存在或为空，自动生成 admin key 并打印到控制台（一次性显示）。

**角色体系**：
- `admin`：可访问 `/admin/keys/*` 管理端点，创建/删除 key；禁止自删当前 key
- `user`：只能访问 `/chat`、`/memories`、`/evaluate` 等业务端点

### 6.2 用户隔离

每个 `user_id` 在 ChromaDB 中拥有独立的 `mem_{user_id}` collection，记忆数据完全隔离。`user_id` 从鉴权层提取，业务层无需信任客户端传入的用户标识，防止横向越权。

对话历史在 Redis 中以 `history:{user_id}` 隔离。

### 6.3 设计权衡

| 决策 | 选择 | 放弃的替代方案 | 理由 |
|------|------|---------------|------|
| 存储方式 | JSON 文件 | 数据库 / Redis | 企业内网场景，key 数量有限，文件已足够 |
| Key 生成 | secrets.token_urlsafe | UUID | cryptographically secure，避免可预测 |
| 用户识别 | 从 key 提取 user_id | JWT | 无需 token 刷新逻辑，内网场景简单可靠 |

---

## 7. 知识库构建（rebuild_kb.py / loaders/）

### 7.1 增量更新机制

`rebuild_kb.py` 基于 **content_hash（MD5）** 实现增量同步，每次运行：

```
扫描 ./docs 文件 → 计算 content_hash
     ↓
与 ChromaDB 已存 chunk 的 content_hash 对比
     ↓
new_docs    → 直接插入
changed_docs → 删除旧 chunks + 旧父块 → 重新分块 + embed + 插入
deleted_docs → 删除 chunks + 父块（仅限 source_type=="file"，不影响 HuggingFace 导入数据）
unchanged_docs → 跳过
```

增量检测粒度为**文档级**（doc_id），避免对未变更文档重复 embed（embed 是主要时间成本）。

### 7.2 文档加载器（loaders/）

`file_loader.py` 支持 `.md`、`.txt`、`.json` 三种格式，输出标准化 doc dict：

```python
{
  "id": "sample_policy_a1b2c3d4",   # stem + MD5前8位
  "text": "...",                      # 归一化文本（去空行、统一换行）
  "content_hash": "...",              # MD5，用于变更检测
  "topic": "sample_policy",          # 文件名（不含扩展名）
  "category": "external_docs",       # 来源分类
  "title": "sample_policy.md",       # 文件名
  "source_type": "file",
  "source_path": "sample_policy.md", # 相对于 docs/ 的路径
}
```

`kb_sources.json` 配置文档目录，支持多目录来源扩展。

### 7.3 设计权衡

| 决策 | 选择 | 放弃的替代方案 | 理由 |
|------|------|---------------|------|
| 变更检测 | content_hash | 文件 mtime | hash 基于内容，mtime 会被 git checkout 等操作误触发 |
| 删除保护 | 只删 source_type=="file" | 全量删除 | 避免误删 HuggingFace 等非文件来源的数据 |
| 文档 ID | stem + MD5 | 路径全哈希 | stem 保留可读性，MD5 保证唯一性 |

---

## 8. 评测体系（evaluate.py / app.py）

### 8.1 传统指标

固定评测集（`evaluate.py` 中的 `EVAL_DATASET`）包含问题、标准答案、预期 topic：

- **答案正确率**：LLM 语义评测（无需完全匹配措辞），`_llm_judge`
- **检索准确率**：检索到的 topic 是否与预期 topic 一致
- **重试率**：反思纠错循环触发次数
- **延迟统计**：avg / min / max

### 8.2 RAGAS 四维指标

受 RAGAS 框架启发，实现四个维度的 RAG 质量评估（`RAGEvaluator`）：

| 维度 | 计算方式 | 意义 |
|------|---------|------|
| 检索召回率 | `|命中相关doc| / |全部相关doc|` | 集合运算，无 LLM 开销 |
| 检索精确率 | `|命中相关doc| / |检索返回doc数|` | 集合运算，无 LLM 开销 |
| 答案忠实度 | LLM 拆解原子陈述，逐一验证是否有文档依据 | 量化幻觉程度 |
| 答案相关性 | LLM 评估答案是否直接、完整回答了问题 | 量化答非所问程度 |

四维指标每题仅额外消耗 2 次 LLM 调用（忠实度 + 相关性），成本可控。

### 8.3 反思纠错循环

每道题最多 3 次检索-生成-反思循环：

```
检索 → 生成 → 反思（LLM 判断 quality=good/bad）
  └── bad → 改写检索词 → 重新检索 → 生成 → 反思
  └── good / 超过3次 → 输出答案
```

反思 LLM 同时输出 `new_query`，用于下一轮检索优化。

### 8.4 双模式评测

| 模式 | 触发 | 说明 |
|------|------|------|
| `fixed` | `POST /evaluate {"mode":"fixed"}` | 对预设 EVAL_DATASET 重新检索+生成+评测 |
| `custom` | `POST /evaluate {"mode":"custom", "items":[...]}` | 对前端传入的真实对话记录直接评测（无需重新检索） |

`custom` 模式用于对生产流量抽样评测，无需重跑检索。

评测结果以 SSE 事件逐题推送（`eval_progress`），最终报告以 `eval_report_{timestamp}.json` 保存到项目根目录。

### 8.5 设计权衡

| 决策 | 选择 | 放弃的替代方案 | 理由 |
|------|------|---------------|------|
| 答案评测 | LLM 语义判断 | 字符串匹配 / ROUGE | 中文 QA 语义等价形式多样，精确匹配误判率高 |
| 四维指标 | 自实现 RAGAS 风格 | 直接引入 ragas 库 | 避免 ragas 库重依赖，关键逻辑自主可控 |
| 评测结果 | SSE 流式推送 | 同步等待 | 多题评测耗时长，流式推送改善用户体验 |

---

## 9. 环境变量与外部依赖汇总

### 9.1 环境变量

| 变量 | 必填 | 用途 | 默认值 |
|------|------|------|--------|
| `DEEPSEEK_API_KEY` | 是 | DeepSeek LLM API 密钥 | — |
| `REDIS_HOST` | 否 | Redis 主机 | `localhost` |
| `REDIS_PORT` | 否 | Redis 端口 | `6379` |
| `HF_ENDPOINT` | 否 | HuggingFace 镜像（国内） | `https://huggingface.co` |
| `HF_HUB_OFFLINE` | 否 | 强制离线使用本地缓存 | `1`（代码默认设置） |

### 9.2 关键外部依赖

| 依赖 | 版本约束 | 用途 |
|------|---------|------|
| FastAPI + uvicorn | — | Web 框架 + ASGI 服务器 |
| openai SDK | — | 调用 DeepSeek（兼容 OpenAI API） |
| chromadb | — | 向量数据库 |
| sentence-transformers | — | BGE-small-zh Embedding + BGE-reranker Rerank |
| redis-py | — | 对话历史存储 |
| jieba | — | BM25 中文分词 |

### 9.3 模型文件

| 模型 | 大小 | 用途 |
|------|------|------|
| `BAAI/bge-small-zh-v1.5` | ~95MB | 文本 Embedding |
| `BAAI/bge-reranker-base` | ~270MB | Cross-Encoder 精排 |

模型文件由 sentence-transformers 自动下载到 HuggingFace 缓存目录，支持离线缓存复用。
