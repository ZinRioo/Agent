"""
企业智能知识库问答 Agent 系统
整合：多Agent路由 / RAG检索 / 长期记忆 / 反思纠错 / 流式输出

启动：python -m uvicorn app:app --reload --port 8000
"""
import os
import json
import datetime

import redis
from fastapi import Depends, FastAPI, Header, HTTPException
from fastapi.staticfiles import StaticFiles
from fastapi.responses import StreamingResponse, JSONResponse, FileResponse
from pydantic import BaseModel, Field, field_validator

from kb_config import (
    get_db_client, ensure_mem_collection,
    get_mem_collection, KB_COLLECTION,
)
from auth import (
    require_auth, require_admin, init_keys,
    load_keys, create_key, delete_key,
)
from agents import run_agent_stream, list_agents
from evaluate import run_evaluation_stream, run_custom_eval_stream

# ── 初始化 ────────────────────────────────────────────────
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
db_client = get_db_client()
init_keys()

redis_client = redis.Redis(
    host=os.environ.get("REDIS_HOST", "localhost"),
    port=int(os.environ.get("REDIS_PORT", 6379)),
    decode_responses=True,
)

app = FastAPI(title="企业智能问答 Agent")
app.mount("/static", StaticFiles(directory=os.path.join(BASE_DIR, "static")), name="static")


# ── Pydantic 模型 ─────────────────────────────────────────

chat_log: list = []


class ChatRequest(BaseModel):
    message: str


class ChatLogRequest(BaseModel):
    question: str
    answer: str
    route: str = "general"


class EvalRequest(BaseModel):
    mode: str = "fixed"          # "fixed" | "custom"
    items: list = []             # custom 模式：[{question, answer, route}]


class CreateKeyRequest(BaseModel):
    user_id: str = Field(..., min_length=1)
    role: str = "user"

    @field_validator("user_id")
    @classmethod
    def user_id_must_be_valid(cls, v: str) -> str:
        import re
        if not re.match(r'^[a-zA-Z0-9_-]+$', v):
            raise ValueError("user_id 只允许字母、数字、下划线和连字符")
        return v

    @field_validator("role")
    @classmethod
    def role_must_be_valid(cls, v: str) -> str:
        if v not in ("admin", "user"):
            raise ValueError("role must be 'admin' or 'user'")
        return v


# ── API 路由 ─────────────────────────────────────────────

@app.get("/")
async def index():
    return FileResponse(os.path.join(BASE_DIR, "static", "index.html"))


@app.post("/chat")
async def chat(req: ChatRequest, user: dict = Depends(require_auth)):
    return StreamingResponse(
        run_agent_stream(req.message, user["user_id"]),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"}
    )


@app.post("/chat-logs")
async def add_chat_log(req: ChatLogRequest, _: dict = Depends(require_auth)):
    """前端聊天完成后调用，保存 Q&A 到对话记录"""
    chat_log.append({
        "id": f"U{len(chat_log)+1:03d}",
        "question": req.question,
        "answer": req.answer,
        "route": req.route,
        "timestamp": datetime.datetime.now().isoformat()
    })
    if len(chat_log) > 100:
        chat_log.pop(0)
    return JSONResponse({"status": "ok", "total": len(chat_log)})


@app.get("/chat-logs")
async def get_chat_logs(_: dict = Depends(require_auth)):
    return JSONResponse({"logs": list(reversed(chat_log))})


@app.delete("/chat-logs")
async def clear_chat_logs(_: dict = Depends(require_auth)):
    chat_log.clear()
    return JSONResponse({"status": "cleared"})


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


@app.delete("/history")
async def clear_history(user: dict = Depends(require_auth)):
    """清除当前用户的对话历史"""
    redis_client.delete(f"history:{user['user_id']}")
    return JSONResponse({"status": "cleared"})


@app.delete("/memories")
async def clear_memories(user: dict = Depends(require_auth)):
    ensure_mem_collection(db_client, user["user_id"])
    mem_col = get_mem_collection(user["user_id"])
    results = db_client.query(mem_col, filter='id != ""', output_fields=["id"])
    ids = [r["id"] for r in results]
    if ids:
        db_client.delete(mem_col, ids=ids)
    return JSONResponse({"status": "cleared"})


@app.get("/health")
async def health():
    kb_ready = db_client.has_collection(KB_COLLECTION)
    return JSONResponse({
        "status": "ok",
        "kb_ready": kb_ready,
    })


@app.get("/auth-status")
async def auth_status():
    return JSONResponse({"enabled": True})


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
    x_api_key: str = Header(...),   # 重新读取以检测自删除
):
    """删除指定 key；不允许删除自身当前使用的 key。"""
    if key == x_api_key:
        raise HTTPException(status_code=400, detail="Cannot delete your own key")
    if not delete_key(key):
        raise HTTPException(status_code=404, detail="Key not found")
    return JSONResponse({"status": "deleted"})


@app.get("/skills")
async def get_skills(_: dict = Depends(require_auth)):
    return JSONResponse({
        "skills": [agent.to_info_dict() for agent in list_agents()]
    })


# ── 评测模块 ─────────────────────────────────────────────

@app.post("/evaluate")
async def evaluate(req: EvalRequest, _: dict = Depends(require_auth)):
    if req.mode == "custom":
        generator = run_custom_eval_stream(req.items)
    else:
        generator = run_evaluation_stream()
    return StreamingResponse(
        generator,
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"}
    )


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("app:app", host="0.0.0.0", port=8000, reload=True)
