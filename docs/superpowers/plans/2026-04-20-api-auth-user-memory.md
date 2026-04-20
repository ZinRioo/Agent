# Multi-User API Auth + Memory Isolation Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Replace the single global `APP_API_KEY` with a per-user key store, expose admin CRUD endpoints, and isolate each user's FAISS memory in its own collection.

**Architecture:** New `auth.py` owns key persistence (`api_keys.json`) and FastAPI dependencies. `kb_config.py` gains `get_mem_collection(user_id)`. `app.py` threads `user_id` from the auth dependency through `run_agent_stream` → `_execute_tool` so every memory operation hits the right collection.

**Tech Stack:** FastAPI, FAISS (`faiss_store.FaissClient`), Python `secrets`, pytest

---

## File Map

| File | Change | Responsibility |
|------|--------|----------------|
| `auth.py` | **Create** | Key load/save/verify/create/delete, FastAPI `require_auth`/`require_admin`, `init_keys` |
| `tests/__init__.py` | **Create** | Marks tests directory as package |
| `tests/test_auth.py` | **Create** | Unit tests for `auth.py` (no FastAPI, no FAISS) |
| `kb_config.py` | **Modify** | Remove `MEM_COLLECTION`, add `get_mem_collection(user_id)`, update `ensure_mem_collection` signature |
| `app.py` | **Modify** | Replace old auth, call `init_keys()`, stub memory tools, update `_execute_tool`/`run_agent_stream`/endpoints, add admin routes |
| `.gitignore` | **Modify** | Add `api_keys.json` |

---

## Task 1: Create `auth.py` — core key management

**Files:**
- Create: `auth.py`
- Create: `tests/__init__.py`
- Create: `tests/test_auth.py`

- [ ] **Step 1.1: Create `tests/__init__.py`**

```python
```
(Empty file — marks the directory as a Python package.)

- [ ] **Step 1.2: Write failing tests in `tests/test_auth.py`**

```python
"""Unit tests for auth.py key management."""
import auth


def test_create_and_verify_key(tmp_path, monkeypatch):
    monkeypatch.setattr(auth, "KEYS_FILE", str(tmp_path / "api_keys.json"))
    key = auth.create_key("alice", role="user")
    assert key.startswith("sk-")
    user = auth.verify_key(key)
    assert user["user_id"] == "alice"
    assert user["role"] == "user"
    assert "created_at" in user


def test_verify_invalid_key(tmp_path, monkeypatch):
    monkeypatch.setattr(auth, "KEYS_FILE", str(tmp_path / "api_keys.json"))
    assert auth.verify_key("not-a-real-key") is None


def test_delete_key(tmp_path, monkeypatch):
    monkeypatch.setattr(auth, "KEYS_FILE", str(tmp_path / "api_keys.json"))
    key = auth.create_key("bob", role="user")
    assert auth.delete_key(key) is True
    assert auth.verify_key(key) is None
    assert auth.delete_key(key) is False  # already gone


def test_init_keys_creates_admin_when_empty(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(auth, "KEYS_FILE", str(tmp_path / "api_keys.json"))
    auth.init_keys()
    captured = capsys.readouterr()
    assert "[AUTH]" in captured.out
    keys = auth.load_keys()
    assert any(v["role"] == "admin" for v in keys.values())


def test_init_keys_noop_when_keys_exist(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(auth, "KEYS_FILE", str(tmp_path / "api_keys.json"))
    auth.create_key("existing_admin", role="admin")
    auth.init_keys()  # must NOT print or create a second key
    captured = capsys.readouterr()
    assert captured.out == ""
    assert len(auth.load_keys()) == 1
```

- [ ] **Step 1.3: Run tests — confirm they FAIL**

```
python -m pytest tests/test_auth.py -v
```

Expected: `ModuleNotFoundError: No module named 'auth'`

- [ ] **Step 1.4: Create `auth.py`**

```python
"""
API Key 鉴权模块。

存储：api_keys.json（项目根目录）
格式：{"<key>": {"user_id": str, "role": "admin"|"user", "created_at": str}}
"""
import json
import os
import secrets
import datetime

from fastapi import Header, HTTPException, Depends

KEYS_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "api_keys.json")


def load_keys() -> dict:
    """读取 api_keys.json；文件不存在时返回空字典。"""
    if not os.path.exists(KEYS_FILE):
        return {}
    with open(KEYS_FILE, "r", encoding="utf-8") as f:
        return json.load(f)


def save_keys(keys: dict) -> None:
    """原子写入：先写临时文件，再 os.replace。"""
    tmp = KEYS_FILE + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(keys, f, ensure_ascii=False, indent=2)
    os.replace(tmp, KEYS_FILE)


def verify_key(key: str) -> dict | None:
    """验证 key；有效时返回 {"user_id", "role", "created_at"}，否则 None。"""
    return load_keys().get(key)


def create_key(user_id: str, role: str = "user") -> str:
    """生成新 key，持久化后返回 key 字符串。"""
    keys = load_keys()
    new_key = "sk-" + secrets.token_urlsafe(32)
    keys[new_key] = {
        "user_id": user_id,
        "role": role,
        "created_at": datetime.datetime.now().isoformat(),
    }
    save_keys(keys)
    return new_key


def delete_key(key: str) -> bool:
    """删除 key；存在返回 True，不存在返回 False。"""
    keys = load_keys()
    if key not in keys:
        return False
    del keys[key]
    save_keys(keys)
    return True


def init_keys() -> None:
    """首次启动时若无任何 key，自动创建 admin key 并打印到控制台。"""
    if load_keys():
        return
    admin_key = create_key("admin", role="admin")
    print(f"\n[AUTH] 首次启动，已生成管理员 Key：{admin_key}")
    print("      请妥善保存，此 Key 只在控制台显示一次。\n")


# ── FastAPI 依赖 ────────────────────────────────────────────

def require_auth(x_api_key: str = Header(...)) -> dict:
    """验证 X-API-Key header；返回 {"user_id": ..., "role": ...}。"""
    user = verify_key(x_api_key)
    if user is None:
        raise HTTPException(status_code=401, detail="Invalid API key")
    return user


def require_admin(user: dict = Depends(require_auth)) -> dict:
    """在 require_auth 基础上要求 role == "admin"，否则 403。"""
    if user.get("role") != "admin":
        raise HTTPException(status_code=403, detail="Admin access required")
    return user
```

- [ ] **Step 1.5: Run tests — confirm they PASS**

```
python -m pytest tests/test_auth.py -v
```

Expected: 5 tests PASSED

- [ ] **Step 1.6: Commit**

```
git add auth.py tests/__init__.py tests/test_auth.py
git commit -m "feat: add auth module with multi-user API key management"
```

---

## Task 2: Update `kb_config.py` — per-user memory collections

**Files:**
- Modify: `kb_config.py`

- [ ] **Step 2.1: Write failing test for `get_mem_collection` in `tests/test_auth.py`**

Append to the end of `tests/test_auth.py`:

```python
def test_get_mem_collection():
    from kb_config import get_mem_collection
    assert get_mem_collection("alice") == "mem_alice"
    assert get_mem_collection("bob") == "mem_bob"
```

- [ ] **Step 2.2: Run test — confirm it FAILS**

```
python -m pytest tests/test_auth.py::test_get_mem_collection -v
```

Expected: `ImportError: cannot import name 'get_mem_collection'`

- [ ] **Step 2.3: Edit `kb_config.py`**

Remove line 9:
```python
MEM_COLLECTION = "user_memory"
```

Replace the `ensure_mem_collection` function (lines 39-41):
```python
# OLD:
def ensure_mem_collection(client: FaissClient):
    if not client.has_collection(MEM_COLLECTION):
        client.create_collection(MEM_COLLECTION)
```

With:
```python
def get_mem_collection(user_id: str) -> str:
    """返回用户专属 memory collection 名称，如 mem_alice。"""
    return f"mem_{user_id}"


def ensure_mem_collection(client: FaissClient, user_id: str) -> None:
    """如果用户的 memory collection 不存在则创建。"""
    col = get_mem_collection(user_id)
    if not client.has_collection(col):
        client.create_collection(col)
```

- [ ] **Step 2.4: Run test — confirm it PASSES**

```
python -m pytest tests/test_auth.py::test_get_mem_collection -v
```

Expected: PASSED

- [ ] **Step 2.5: Commit**

```
git add kb_config.py tests/test_auth.py
git commit -m "feat: add per-user memory collection helpers to kb_config"
```

---

## Task 3: Update `app.py` — replace auth infrastructure

**Files:**
- Modify: `app.py`

- [ ] **Step 3.1: Update imports at top of `app.py`**

Replace lines 17-20:
```python
# OLD:
from kb_config import (
    get_db_client, embed, ensure_mem_collection,
    KB_COLLECTION, MEM_COLLECTION, search_kb
)
```

With:
```python
from kb_config import (
    get_db_client, embed, ensure_mem_collection,
    get_mem_collection, KB_COLLECTION, search_kb
)
from auth import (
    require_auth, require_admin, init_keys,
    load_keys, create_key, delete_key, verify_key,
)
```

- [ ] **Step 3.2: Update initialization block (lines 34-37)**

Replace:
```python
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
APP_API_KEY = os.environ.get("APP_API_KEY", "").strip()
db_client = get_db_client()
ensure_mem_collection(db_client)
```

With:
```python
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
db_client = get_db_client()
init_keys()
```

- [ ] **Step 3.3: Remove the old `require_api_key` function (lines 46-50)**

Delete:
```python
def require_api_key(x_api_key: str | None = Header(default=None)):
    if not APP_API_KEY:
        return
    if x_api_key != APP_API_KEY:
        raise HTTPException(status_code=401, detail="Invalid API key")
```

- [ ] **Step 3.4: Stub out `save_memory` and `get_memories` function bodies**

These functions are registered by the `@tool` decorator (for LLM schema generation only). Their actual execution now happens inside `_execute_tool` where `user_id` is available. Replace the bodies:

```python
@tool(descriptions={
    "content": "要保存的信息内容（简洁的事实陈述）",
})
def save_memory(content: str) -> str:
    """将用户提供的重要个人信息保存到长期记忆，以便跨会话使用。
适用于：用户主动告知姓名、职位、偏好、待办等需要长期记忆的信息。"""
    return ""  # 实际执行在 _execute_tool，由 user_id 决定写入哪个 collection


@tool(descriptions={
    "query": "检索记忆的查询语句",
    "top_k": "返回记忆条数，默认 3",
})
def get_memories(query: str, top_k: int = 3) -> str:
    """从用户的长期记忆库中检索相关信息。
适用于：用户询问之前说过的内容，或需要结合用户个人信息个性化回答时。"""
    return ""  # 实际执行在 _execute_tool，由 user_id 决定读取哪个 collection
```

- [ ] **Step 3.5: Update `/auth-status` endpoint**

Replace:
```python
@app.get("/auth-status")
async def auth_status():
    return JSONResponse({"enabled": bool(APP_API_KEY)})
```

With:
```python
@app.get("/auth-status")
async def auth_status():
    return JSONResponse({"enabled": True})
```

- [ ] **Step 3.6: Verify the app starts without errors**

```
python -c "import app; print('OK')"
```

Expected: `OK` (or warnings from models loading, but no ImportError / NameError)

- [ ] **Step 3.7: Commit**

```
git add app.py
git commit -m "feat: replace single APP_API_KEY with multi-user auth module"
```

---

## Task 4: Update `app.py` — propagate `user_id` through agent pipeline

**Files:**
- Modify: `app.py`

- [ ] **Step 4.1: Replace `_execute_tool`**

Replace the entire `_execute_tool` function:

```python
# OLD signature:
def _execute_tool(tool_name: str, args: dict) -> tuple[str, list | None]:
```

With:

```python
def _execute_tool(tool_name: str, args: dict, user_id: str) -> tuple[str, list | None]:
    """执行工具，返回 (result_text, sources_or_None)。"""
    if tool_name == "hybrid_search":
        docs = hybrid_search(
            args.get("query", ""),
            top_k=int(args.get("top_k", 5)),
            rerank_top_n=int(args.get("rerank_top_n", 3)),
        )
        return _format_hybrid_results(docs)

    elif tool_name == "get_memories":
        ensure_mem_collection(db_client, user_id)
        mem_col = get_mem_collection(user_id)
        stats = db_client.get_collection_stats(mem_col)
        if stats["row_count"] == 0:
            return "暂无相关记忆。", None
        vec = embed([args.get("query", "")])[0]
        results = db_client.search(
            mem_col, [vec],
            limit=min(int(args.get("top_k", 3)), stats["row_count"]),
            output_fields=["text", "created_at"],
        )
        hits = results[0] if results else []
        if not hits:
            return "暂无相关记忆。", None
        return "\n".join(
            f"[{h['entity']['created_at'][:10]}] {h['entity']['text']}"
            for h in hits
        ), None

    elif tool_name == "save_memory":
        content = args.get("content", "")
        if not content:
            return "保存失败：内容为空。", None
        ensure_mem_collection(db_client, user_id)
        mem_col = get_mem_collection(user_id)
        mem_id = f"mem_{datetime.datetime.now().strftime('%Y%m%d%H%M%S%f')}"
        vec = embed([content])[0]
        db_client.insert(mem_col, [{
            "id": mem_id,
            "vector": vec,
            "text": content,
            "created_at": datetime.datetime.now().isoformat(),
        }])
        return f"已保存：{content}", None

    return f"未知工具：{tool_name}", None
```

- [ ] **Step 4.2: Update `run_agent_stream` signature and `_execute_tool` call**

Change the function signature from:
```python
def run_agent_stream(user_input: str):
```
To:
```python
def run_agent_stream(user_input: str, user_id: str):
```

Inside the function, find the call to `_execute_tool`:
```python
result_text, sources = _execute_tool(name, args)
```
Replace with:
```python
result_text, sources = _execute_tool(name, args, user_id)
```

- [ ] **Step 4.3: Update `/chat` endpoint**

Replace:
```python
@app.post("/chat")
async def chat(req: ChatRequest, _: None = Depends(require_api_key)):
    return StreamingResponse(
        run_agent_stream(req.message),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"}
    )
```

With:
```python
@app.post("/chat")
async def chat(req: ChatRequest, user: dict = Depends(require_auth)):
    return StreamingResponse(
        run_agent_stream(req.message, user["user_id"]),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"}
    )
```

- [ ] **Step 4.4: Update `/memories` GET endpoint**

Replace:
```python
@app.get("/memories")
async def list_memories(_: None = Depends(require_api_key)):
    stats = db_client.get_collection_stats(MEM_COLLECTION)
    if stats["row_count"] == 0:
        return JSONResponse({"memories": []})
    results = db_client.query(
        MEM_COLLECTION, filter='id != ""',
        output_fields=["id", "text", "created_at"]
    )
    memories = sorted([
        {"id": r["id"], "content": r["text"], "date": r["created_at"][:10]}
        for r in results
    ], key=lambda x: x["date"], reverse=True)
    return JSONResponse({"memories": memories})
```

With:
```python
@app.get("/memories")
async def list_memories(user: dict = Depends(require_auth)):
    ensure_mem_collection(db_client, user["user_id"])
    mem_col = get_mem_collection(user["user_id"])
    stats = db_client.get_collection_stats(mem_col)
    if stats["row_count"] == 0:
        return JSONResponse({"memories": []})
    results = db_client.query(
        mem_col, filter='id != ""',
        output_fields=["id", "text", "created_at"]
    )
    memories = sorted([
        {"id": r["id"], "content": r["text"], "date": r["created_at"][:10]}
        for r in results
    ], key=lambda x: x["date"], reverse=True)
    return JSONResponse({"memories": memories})
```

- [ ] **Step 4.5: Update `/memories` DELETE endpoint**

Replace:
```python
@app.delete("/memories")
async def clear_memories(_: None = Depends(require_api_key)):
    results = db_client.query(MEM_COLLECTION, filter='id != ""', output_fields=["id"])
    ids = [r["id"] for r in results]
    if ids:
        db_client.delete(MEM_COLLECTION, ids=ids)
    return JSONResponse({"status": "cleared"})
```

With:
```python
@app.delete("/memories")
async def clear_memories(user: dict = Depends(require_auth)):
    ensure_mem_collection(db_client, user["user_id"])
    mem_col = get_mem_collection(user["user_id"])
    results = db_client.query(mem_col, filter='id != ""', output_fields=["id"])
    ids = [r["id"] for r in results]
    if ids:
        db_client.delete(mem_col, ids=ids)
    return JSONResponse({"status": "cleared"})
```

- [ ] **Step 4.6: Update all remaining endpoints that still use `require_api_key`**

Search for any remaining uses:

```
python -m grep -n "require_api_key" app.py
```

For each match, replace `_: None = Depends(require_api_key)` with `_: dict = Depends(require_auth)`.

The affected endpoints are: `/chat-logs` POST, `/chat-logs` GET, `/chat-logs` DELETE, `/evaluate`, `/skills`.

Example replacement for `/chat-logs` POST:
```python
# OLD:
async def add_chat_log(req: ChatLogRequest, _: None = Depends(require_api_key)):
# NEW:
async def add_chat_log(req: ChatLogRequest, _: dict = Depends(require_auth)):
```

Apply same pattern to all remaining `require_api_key` usages.

- [ ] **Step 4.7: Verify no remaining references to `require_api_key` or `MEM_COLLECTION`**

```
python -m grep -n "require_api_key\|MEM_COLLECTION\|APP_API_KEY" app.py
```

Expected: no output (zero matches).

- [ ] **Step 4.8: Verify import works**

```
python -c "import app; print('OK')"
```

Expected: `OK`

- [ ] **Step 4.9: Commit**

```
git add app.py
git commit -m "feat: propagate user_id through agent pipeline for memory isolation"
```

---

## Task 5: Add admin routes to `app.py`

**Files:**
- Modify: `app.py`

- [ ] **Step 5.1: Add `CreateKeyRequest` Pydantic model**

After the existing `EvalRequest` model definition (around line 358), add:

```python
class CreateKeyRequest(BaseModel):
    user_id: str
    role: str = "user"
```

- [ ] **Step 5.2: Add admin routes**

After the `/auth-status` route, add:

```python
# ── Admin: Key 管理 ───────────────────────────────────────

@app.get("/admin/keys")
async def admin_list_keys(_: dict = Depends(require_admin)):
    """列出所有 key（只显示前 8 位，保护完整 key 不暴露）。"""
    keys = load_keys()
    return JSONResponse({
        "keys": [
            {
                "key_preview": k[:8] + "****",
                "user_id": v["user_id"],
                "role": v["role"],
                "created_at": v["created_at"],
            }
            for k, v in keys.items()
        ]
    })


@app.post("/admin/keys")
async def admin_create_key(req: CreateKeyRequest, _: dict = Depends(require_admin)):
    """创建新 key，返回完整 key（仅此一次）。"""
    new_key = create_key(req.user_id, req.role)
    return JSONResponse({"key": new_key, "user_id": req.user_id, "role": req.role})


@app.delete("/admin/keys/{key}")
async def admin_delete_key(
    key: str,
    _: dict = Depends(require_admin),
    x_api_key: str = Header(...),
):
    """删除指定 key；不允许删除自身当前使用的 key。"""
    if key == x_api_key:
        raise HTTPException(status_code=400, detail="Cannot delete your own key")
    if not delete_key(key):
        raise HTTPException(status_code=404, detail="Key not found")
    return JSONResponse({"status": "deleted"})
```

- [ ] **Step 5.3: Verify import works**

```
python -c "import app; print('OK')"
```

Expected: `OK`

- [ ] **Step 5.4: Commit**

```
git add app.py
git commit -m "feat: add admin API key management routes (/admin/keys)"
```

---

## Task 6: Cleanup

**Files:**
- Modify: `.gitignore`
- Delete: `faiss_db/user_memory/` (if present)

- [ ] **Step 6.1: Add `api_keys.json` to `.gitignore`**

Append to `.gitignore`:

```
# API Keys (auto-generated, contains secrets)
api_keys.json
```

- [ ] **Step 6.2: Delete old shared memory collection if it exists**

```
python -c "
import shutil, os
path = 'faiss_db/user_memory'
if os.path.exists(path):
    shutil.rmtree(path)
    print(f'Deleted {path}')
else:
    print('Not found, nothing to delete')
"
```

- [ ] **Step 6.3: Run all tests**

```
python -m pytest tests/ -v
```

Expected: all 6 tests PASS

- [ ] **Step 6.4: Smoke test — start server and verify auth is active**

```
python -m uvicorn app:app --port 8000
```

On first run, expect console output:
```
[AUTH] 首次启动，已生成管理员 Key：sk-xxxxxxxx...
      请妥善保存，此 Key 只在控制台显示一次。
```

In a second terminal, verify unauthenticated request is rejected:
```
curl -s http://localhost/chat -X POST -H "Content-Type: application/json" -d "{\"message\":\"hi\"}"
```
Expected: `{"detail":"Invalid API key"}` with HTTP 422 or 401.

Verify admin key works:
```
curl -s http://localhost/admin/keys -H "X-API-Key: <your-admin-key>"
```
Expected: JSON list of keys.

- [ ] **Step 6.5: Final commit**

```
git add .gitignore
git commit -m "chore: add api_keys.json to gitignore, remove legacy user_memory collection"
```

---

## Self-Review Checklist

- [x] **Spec coverage:** `auth.py` (Task 1) ✓ · `kb_config.py` changes (Task 2) ✓ · Admin routes (Task 5) ✓ · user_id propagation (Task 4) ✓ · `/memories` isolation (Task 4) ✓ · old `user_memory` deletion (Task 6) ✓ · `.gitignore` (Task 6) ✓
- [x] **No placeholders:** All steps have actual code.
- [x] **Type consistency:** `ensure_mem_collection(client, user_id)` signature is consistent across Task 2 (definition) and Task 4 (call sites). `get_mem_collection(user_id)` is consistent throughout. `_execute_tool(name, args, user_id)` matches definition in Task 4.1 and call site in Task 4.2.
- [x] **Scope:** Two independent concerns (auth + memory) but tightly coupled via `user_id` — correct to keep in one plan.
