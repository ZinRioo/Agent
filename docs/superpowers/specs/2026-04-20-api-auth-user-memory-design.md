# 设计文档：多用户 API 鉴权 + 按用户 ID 隔离记忆

**日期：** 2026-04-20
**状态：** 已确认，待实现

---

## 背景

当前系统使用单一全局 `APP_API_KEY` 做鉴权，记忆存储于共享的 `user_memory` collection，无法区分不同用户。本次改造目标：
1. 支持多用户独立 API Key，并提供运行时管理接口
2. 记忆数据按用户 ID 隔离，互不干扰

---

## 一、鉴权模块（`auth.py`）

### 数据存储

新建 `api_keys.json`（项目根目录），格式：

```json
{
  "sk-admin-xxxx": {"user_id": "admin", "role": "admin", "created_at": "2026-04-20T00:00:00"},
  "sk-user-yyyy":  {"user_id": "alice",  "role": "user",  "created_at": "2026-04-20T00:00:00"}
}
```

- `role` 取值：`"admin"` 或 `"user"`
- Key 由 `secrets.token_urlsafe(32)` 生成

### 核心函数

| 函数 | 说明 |
|------|------|
| `load_keys() -> dict` | 读取 `api_keys.json`，文件不存在时返回空字典 |
| `save_keys(keys: dict)` | 原子写入（先写临时文件再重命名） |
| `verify_key(key: str) -> dict \| None` | 验证 key，返回用户信息或 None |
| `create_key(user_id: str, role: str) -> str` | 生成并持久化新 key，返回 key 字符串 |
| `delete_key(key: str) -> bool` | 删除 key，返回是否存在 |
| `init_keys()` | 首次启动时若无 key，自动创建 admin key 并打印到控制台 |

### FastAPI 依赖

```python
def require_auth(x_api_key: str = Header(...)) -> dict:
    """验证 key，返回 {"user_id": ..., "role": ...}"""

def require_admin(user: dict = Depends(require_auth)) -> dict:
    """在 require_auth 基础上要求 role == "admin"，否则 403"""
```

### 管理接口（需 admin key）

| 方法 | 路径 | 说明 |
|------|------|------|
| `GET` | `/admin/keys` | 列出所有 key（只显示前 8 位 + `****`，不暴露完整 key） |
| `POST` | `/admin/keys` | 创建新 key，body: `{"user_id": str, "role": "user"\|"admin"}` |
| `DELETE` | `/admin/keys/{key}` | 删除指定 key，不允许删除自身 |

### 初始化行为

启动时调用 `init_keys()`：若 `api_keys.json` 不存在或为空，自动生成一个 admin key，输出到控制台：
```
[AUTH] 首次启动，已生成管理员 Key：sk-xxxxxxxx...
      请妥善保存，此 Key 只显示一次。
```

---

## 二、记忆隔离

### Collection 命名规则

每个用户独立一个 FAISS collection，命名规则：

```
mem_{user_id}
```

示例：
- `alice` → `faiss_db/mem_alice/`
- `bob`   → `faiss_db/mem_bob/`

### `kb_config.py` 变更

- **删除** 全局常量 `MEM_COLLECTION = "user_memory"`
- **新增** `get_mem_collection(user_id: str) -> str`，返回 `f"mem_{user_id}"`
- **修改** `ensure_mem_collection(client, user_id: str)`，按需创建用户对应的 collection

### `app.py` 变更

- **`/chat` 接口**：从 `require_auth` 依赖中取出 `user_id`，传入 `run_agent_stream`
- **`run_agent_stream(user_input, user_id)`**：将 `user_id` 透传给 `_execute_tool`
- **`_execute_tool(name, args, user_id)`**：新增 `user_id` 参数，`save_memory`/`get_memories` 分支使用 `get_mem_collection(user_id)` 决定操作哪个 collection
- LLM 可见的工具 schema（`TOOLS` 列表）**不变**，`user_id` 对 LLM 透明
- **`/memories` GET/DELETE**：操作当前用户的 collection

### 数据流

```
POST /chat  {message: "..."}  Header: X-API-Key: sk-user-yyyy
  → require_auth → user = {"user_id": "alice", "role": "user"}
  → run_agent_stream("...", user_id="alice")
      → save_memory(content)  写入  faiss_db/mem_alice/
      → get_memories(query)   读取  faiss_db/mem_alice/
```

### 旧数据处理

- 旧的 `user_memory` collection（`faiss_db/user_memory/`）**不迁移，直接删除**
- 代码中移除所有对 `MEM_COLLECTION` 常量和 `user_memory` 的引用

---

## 三、不在本次范围内

- 用户注册/登录 UI
- Key 的有效期 / 限频
- 前端多用户登录界面（前端仍通过 Header 传 key，由调用方管理）

---

## 四、文件改动清单

| 文件 | 操作 | 说明 |
|------|------|------|
| `auth.py` | **新建** | 鉴权模块 |
| `app.py` | **修改** | 替换鉴权依赖、传递 user_id |
| `kb_config.py` | **修改** | 删除 MEM_COLLECTION，新增 get_mem_collection |
| `api_keys.json` | **自动生成** | 首次启动创建，加入 `.gitignore` |
| `faiss_db/user_memory/` | **删除** | 旧共享记忆 collection |
