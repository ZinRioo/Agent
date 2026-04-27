"""
企业智能知识库问答 Agent 系统
整合：多Agent路由 / RAG检索 / 长期记忆 / 反思纠错 / 流式输出

启动：python -m uvicorn app:app --reload --port 8000
"""
import os
import json
import time
import inspect
import datetime
import threading
import redis
from openai import OpenAI
from fastapi import Depends, FastAPI, Header, HTTPException
from fastapi.staticfiles import StaticFiles
from fastapi.responses import StreamingResponse, JSONResponse, FileResponse
from pydantic import BaseModel, Field, field_validator
from kb_config import (
    get_db_client, embed, ensure_mem_collection,
    get_mem_collection, KB_COLLECTION, search_kb,
    get_user_profile, save_user_profile,
)
from auth import (
    require_auth, require_admin, init_keys,
    load_keys, create_key, delete_key, verify_key,
)
from evaluate import EVAL_DATASET
from rag_pipeline import (
    HybridRetriever, compress_context, build_cited_prompt, RAGEvaluator
)
from skills import get_skill, list_skills
from skills.external_adapter import call_mcp_tool

# ── 初始化 ────────────────────────────────────────────────
llm = OpenAI(
    api_key=os.environ.get("DEEPSEEK_API_KEY"),
    base_url="https://api.deepseek.com"
)

redis_client = redis.Redis(
    host=os.environ.get("REDIS_HOST", "localhost"),
    port=int(os.environ.get("REDIS_PORT", 6379)),
    decode_responses=True,
)
HISTORY_MAX_TURNS = 10   # 保留最近 N 轮对话
HISTORY_TTL = 60 * 60 * 2  # 2 小时无操作后过期

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
db_client = get_db_client()
init_keys()

# 混合检索器（全局单例，懒加载 Reranker 权重）
hybrid_retriever = HybridRetriever(alpha=0.7, use_rerank=True, llm=llm)

app = FastAPI(title="企业智能问答 Agent")
app.mount("/static", StaticFiles(directory=os.path.join(BASE_DIR, "static")), name="static")



# ── 工具装饰器 ────────────────────────────────────────────

_PY_TO_JSON_TYPE = {
    str: "string", int: "integer", float: "number",
    bool: "boolean", list: "array", dict: "object",
}

TOOLS: list = []
TOOL_REGISTRY: dict = {}


def tool(descriptions: dict | None = None):
    """
    装饰器：自动从函数签名和 docstring 生成 OpenAI Function Calling Schema，
    并注册到全局 TOOLS 列表和 TOOL_REGISTRY 字典。

    用法:
        @tool(descriptions={"query": "检索关键词", "top_k": "返回数量"})
        def my_func(query: str, top_k: int = 5) -> str:
            "函数功能描述"
            ...
    """
    def decorator(fn):
        sig = inspect.signature(fn)
        hints = fn.__annotations__
        param_descs = descriptions or {}

        properties: dict = {}
        required: list = []

        for name, param in sig.parameters.items():
            py_type = hints.get(name, str)
            prop: dict = {"type": _PY_TO_JSON_TYPE.get(py_type, "string")}
            if name in param_descs:
                prop["description"] = param_descs[name]
            if param.default is not inspect.Parameter.empty:
                prop["default"] = param.default
            else:
                required.append(name)
            properties[name] = prop

        TOOLS.append({
            "type": "function",
            "function": {
                "name": fn.__name__,
                "description": (fn.__doc__ or "").strip(),
                "parameters": {
                    "type": "object",
                    "properties": properties,
                    "required": required,
                },
            },
        })
        TOOL_REGISTRY[fn.__name__] = fn
        return fn

    return decorator


# ── 核心功能模块 ──────────────────────────────────────────

def search_kb(query: str, top_k: int = 3) -> str:
    """RAG 检索：在知识库中搜索相关文档"""
    _, docs_str = search_kb(db_client, query, top_k)
    return docs_str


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


@tool(descriptions={
    "query": "检索查询语句，使用关键词，不要加疑问词",
    "top_k": "初步检索数量，默认 5",
    "rerank_top_n": "重排后保留数量，默认 3",
})
def hybrid_search(query: str, top_k: int = 8, rerank_top_n: int = 5) -> list:
    """在知识库中执行混合检索（向量+BM25+Rerank），返回最相关的文档块。
所有用户问题都必须先调用此工具检索，再根据结果回答。"""
    return hybrid_retriever.search(query, top_k=top_k, rerank_top_n=rerank_top_n)


def call_tool(tool_name: str, **kwargs):
    return TOOL_REGISTRY[tool_name](**kwargs)

REACT_SYSTEM_PROMPT = (
    "你是一个严格基于知识库的问答助手，只能根据知识库中的内容回答问题。\n\n"
    "工作原则：\n"
    "1. 任何问题都必须先调用 hybrid_search 检索知识库\n"
    "2. 检索结果相关性不足时，换关键词最多再检索一次\n"
    "3. 只根据检索到的文档内容作答，引用时在句尾标注 [1][2] 等编号\n"
    "4. 文档中有部分相关内容时，尽量提炼作答；只有文档完全不涉及该问题时，才回复：'抱歉，知识库中没有关于该问题的内容。'\n"
    "   不得根据自身知识补充、推断或编造任何信息\n"
    "5. 用户提供个人信息 → 调用 save_memory 保存\n"
    "6. 用户询问之前说过的内容 → 调用 get_memories\n"
    "7. 回答简洁，用中文"
)


def _format_hybrid_results(docs: list) -> tuple[str, list]:
    """将 hybrid_search 返回的 doc 列表格式化为 LLM 上下文字符串和 sources 列表。"""
    if not docs:
        return "未找到相关文档。", []
    lines, sources = [], []
    for i, item in enumerate(docs, 1):
        doc = item["doc"]
        topic = doc.get("topic", "")
        text  = doc.get("text", "")
        lines.append(f"[{i}]【{topic}】\n{text}")
        sources.append({
            "ref":         f"[{i}]",
            "doc_id":      doc.get("doc_id", doc.get("id", "")),
            "topic":       topic,
            "title":       doc.get("title", ""),
            "source_type": doc.get("source_type", ""),
            "snippet":     text[:80],
        })
    return "\n\n".join(lines), sources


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
        # 过滤掉结构化画像条目（id=profile_{user_id}）
        profile_id = f"profile_{user_id}"
        hits = [h for h in hits if h.get("id") != profile_id]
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
        now_utc = datetime.datetime.now(datetime.timezone.utc)
        mem_id = f"mem_{now_utc.strftime('%Y%m%d%H%M%S%f')}"
        vec = embed([content])[0]
        db_client.insert(mem_col, [{
            "id": mem_id,
            "vector": vec,
            "text": content,
            "created_at": now_utc.isoformat(),
        }])
        return f"已保存：{content}", None

    return f"未知工具：{tool_name}", None


# ── 用户画像（结构化记忆层）────────────────────────────────

def _extract_user_info(conversation_text: str) -> str:
    """LLM call①：从对话中提取用户个人信息，无则返回空字符串。"""
    resp = llm.chat.completions.create(
        model="deepseek-chat",
        messages=[
            {
                "role": "system",
                "content": (
                    "从以下对话中提取用户的个人信息（职业、技能、偏好、背景等）。\n"
                    "只提取明确表达的事实，不要推断。\n"
                    "如果没有任何用户个人信息，只输出：无\n"
                    "否则用简洁的中文句子描述提取到的信息。"
                ),
            },
            {"role": "user", "content": conversation_text},
        ],
        max_tokens=100,
        temperature=0.0,
    )
    result = resp.choices[0].message.content.strip()
    return "" if result == "无" else result


def _merge_profile(existing: str, new_info: str) -> str:
    """LLM call②：将新信息与现有画像合并，返回更新后的完整画像。"""
    resp = llm.chat.completions.create(
        model="deepseek-chat",
        messages=[
            {
                "role": "system",
                "content": (
                    "将新信息合并到现有用户画像中，输出更新后的完整画像。\n"
                    "保留现有信息，用新信息覆盖冲突字段，去除重复内容。\n"
                    "只输出画像文本，不要解释。"
                ),
            },
            {
                "role": "user",
                "content": f"现有画像：{existing}\n\n新信息：{new_info}",
            },
        ],
        max_tokens=200,
        temperature=0.0,
    )
    return resp.choices[0].message.content.strip()


def _update_profile_background(user_id: str, user_input: str, final_answer: str):
    """后台线程：提取本轮对话中的用户信息，merge 写入用户画像。"""
    try:
        conversation_text = f"用户：{user_input}\nAI：{final_answer}"
        new_info = _extract_user_info(conversation_text)
        if not new_info:
            return
        existing = get_user_profile(db_client, user_id)
        merged = _merge_profile(existing, new_info) if existing else new_info
        save_user_profile(db_client, user_id, merged)
    except Exception:
        pass  # 画像更新失败不影响主流程


# ── 流式 Agent 主处理 ─────────────────────────────────────

def emit_event(event_type: str, **payload):
    body = {"type": event_type, **payload}
    return f"data: {json.dumps(body)}\n\n"


def _route_skill(user_input: str):
    """
    用 LLM 根据问题内容选择最合适的技能，失败时降级到 general。

    路由逻辑：把所有已注册技能的 name + description 列给 LLM，
    让它只返回一个 name；解析失败或返回未知名称时回退到 general。
    """
    candidates = list_skills()
    if len(candidates) == 1:
        return candidates[0]

    skill_list = "\n".join(
        f"- {s.name}: {s.description}" for s in candidates
    )
    try:
        resp = llm.chat.completions.create(
            model="deepseek-chat",
            messages=[
                {
                    "role": "system",
                    "content": (
                        "根据用户问题，从以下技能中选择最合适的一个，"
                        "只输出技能的 name，不要输出其他内容：\n" + skill_list
                    ),
                },
                {"role": "user", "content": user_input},
            ],
            max_tokens=20,
            temperature=0.0,
        )
        name = resp.choices[0].message.content.strip()
        return get_skill(name)
    except Exception:
        pass

    # 降级：返回 general
    try:
        return get_skill("general")
    except KeyError:
        return candidates[0]


def run_agent_stream(user_input: str, user_id: str):
    """
    ReAct Agent 主循环（streaming + Function Calling）

    Thought: LLM 推理，决定调用哪个工具
    Action:  执行工具，拿到观察结果
    Observation: 将结果追加到 messages，再次调用 LLM
    ...直到 LLM 不再调用工具，输出最终答案

    SSE 事件：
      skill   - 路由结果（技能名称和标签）
      tool    - 工具调用提示
      sources - 知识库来源（hybrid_search 后发出）
      text    - 流式答案 token
      done    - 结束标志
    """
    # ── 路由：选择技能 ────────────────────────────────────────
    skill = _route_skill(user_input)
    yield emit_event("skill", name=skill.name, label=skill.label)

    # ── 外部技能：直接调用 MCP adapter，不走 ReAct 循环 ────────
    if skill.adapter == "mcp_stdio":
        yield emit_event("tool", content=f"调用外部技能「{skill.label}」")
        try:
            result = call_mcp_tool(skill.adapter_config, user_input)
        except Exception as e:
            result = f"外部技能调用失败：{e}"
        yield emit_event("text", content=result)
        yield emit_event("done")
        return

    # ── 内置技能：按 allowed_tools 过滤可用工具集 ─────────────
    active_tools = [
        t for t in TOOLS
        if t["function"]["name"] in skill.allowed_tools
    ]

    # ── 从 Redis 加载对话历史 ──────────────────────────────
    history: list = []
    try:
        raw = redis_client.get(f"history:{user_id}")
        if raw:
            history = json.loads(raw)
    except Exception:
        pass  # Redis 不可用时降级为无历史

    # ── 加载用户画像，注入 system prompt ─────────────────────
    profile = get_user_profile(db_client, user_id)
    profile_note = f"\n\n【用户画像】\n{profile}" if profile else ""

    MAX_STEPS = 6
    messages = [
        {"role": "system", "content": skill.system_prompt + profile_note},
        *history,
        {"role": "user",   "content": user_input},
    ]
    final_answer = ""  # 记录最终答案，用于写回历史

    for _ in range(MAX_STEPS):
        # ── Thought: 流式调用 LLM（带 tools）─────────────────────
        call_kwargs: dict = dict(
            model="deepseek-chat",
            messages=messages,
            stream=True,
        )
        if active_tools:
            call_kwargs["tools"] = active_tools
            call_kwargs["tool_choice"] = "auto"
        stream = llm.chat.completions.create(**call_kwargs)

        # 累积流式响应：text token 直接 yield，tool_call delta 按 index 拼接
        tool_call_slots: dict[int, dict] = {}   # index -> {id, name, arguments}
        assistant_text = ""

        for chunk in stream:
            delta = chunk.choices[0].delta

            if delta.content:
                assistant_text += delta.content
                yield emit_event("text", content=delta.content)

            if delta.tool_calls:
                for tc in delta.tool_calls:
                    slot = tool_call_slots.setdefault(
                        tc.index, {"id": "", "name": "", "arguments": ""}
                    )
                    if tc.id:
                        slot["id"] = tc.id
                    if tc.function:
                        if tc.function.name:
                            slot["name"] += tc.function.name
                        if tc.function.arguments:
                            slot["arguments"] += tc.function.arguments

        # 无工具调用 → LLM 已直接输出最终答案，退出循环
        if not tool_call_slots:
            final_answer = assistant_text
            break

        # ── Action: 构造 assistant message 并执行每个工具 ─────────
        ordered_slots = [slot for _, slot in sorted(tool_call_slots.items())]
        messages.append({
            "role": "assistant",
            "content": assistant_text or None,
            "tool_calls": [
                {
                    "id": slot["id"],
                    "type": "function",
                    "function": {"name": slot["name"], "arguments": slot["arguments"]},
                }
                for slot in ordered_slots
            ],
        })

        # ── Observation: 执行工具，收集结果 ──────────────────────
        pending_sources = []
        for slot in ordered_slots:
            name = slot["name"]
            try:
                args = json.loads(slot["arguments"]) if slot["arguments"] else {}
            except json.JSONDecodeError:
                args = {}

            hint = args.get("query") or args.get("content") or ""
            yield emit_event("tool", content=f"调用 {name}({hint!r})")

            result_text, sources = _execute_tool(name, args, user_id)
            if sources:
                pending_sources.extend(sources)

            messages.append({
                "role": "tool",
                "tool_call_id": slot["id"],
                "content": result_text,
            })

        # sources 在下一轮 LLM 回答前发出，确保早于 text 到达前端
        if pending_sources:
            yield emit_event("sources", sources=pending_sources)

    # ── 将本轮对话写回 Redis ───────────────────────────────
    if final_answer:
        try:
            history.append({"role": "user", "content": user_input})
            history.append({"role": "assistant", "content": final_answer})
            history = history[-(HISTORY_MAX_TURNS * 2):]
            redis_client.setex(
                f"history:{user_id}",
                HISTORY_TTL,
                json.dumps(history, ensure_ascii=False),
            )
        except Exception:
            pass  # Redis 不可用时静默跳过

        # ── 异步更新用户画像（不阻塞响应）────────────────────
        threading.Thread(
            target=_update_profile_background,
            args=(user_id, user_input, final_answer),
            daemon=True,
        ).start()

    yield emit_event("done")


# ── API 路由 ─────────────────────────────────────────────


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
        "skills": [
            {
                "name": skill.name,
                "label": skill.label,
                "description": skill.description,
                "allowed_tools": list(skill.allowed_tools),
                "source": skill.source,
                "adapter": skill.adapter,
            }
            for skill in list_skills()
        ]
    })


# ── 评测模块 ─────────────────────────────────────────────

def _llm_judge(question: str, expected: str, actual: str) -> dict:
    """LLM 语义评测，返回 {"correct": bool, "reason": str}"""
    resp = llm.chat.completions.create(
        model="deepseek-chat",
        messages=[
            {
                "role": "system",
                "content": (
                    "你是一个客观的评测员，判断实际答案是否正确回答了问题。\n"
                    "判断标准：语义正确即可，不要求措辞完全一致。\n"
                    "只返回JSON（不要加```）：\n"
                    '{"correct": true/false, "reason": "一句话说明"}'
                )
            },
            {
                "role": "user",
                "content": f"问题：{question}\n标准答案：{expected}\n实际答案：{actual}"
            }
        ]
    )
    try:
        return json.loads(resp.choices[0].message.content)
    except Exception:
        return {"correct": False, "reason": "解析失败"}


def _eval_one_stream(item: dict):
    """
    评测单题（优化版）：
      - 使用混合检索（向量+BM25+Rerank）
      - 上下文压缩 + 引用溯源生成
      - 反思纠错
      - 附加 RAGAS 四维指标
    """
    start        = time.time()
    search_query = item["question"]
    retry_count  = 0
    answer       = ""
    final_docs: list = []
    evaluator    = RAGEvaluator(llm)

    for _ in range(3):
        # 混合检索
        docs = hybrid_retriever.search(search_query, top_k=8, rerank_top_n=5)
        final_docs = docs
        retrieved_topic = docs[0]["doc"].get("topic", "无") if docs else "无"

        # 上下文压缩
        compressed_ctx, _ = compress_context(llm, item["question"], docs)
        if not compressed_ctx:
            compressed_ctx = "\n".join(d["doc"]["text"] for d in docs)

        # 生成
        messages = build_cited_prompt(item["question"], compressed_ctx)
        resp = llm.chat.completions.create(model="deepseek-chat", messages=messages)
        answer = resp.choices[0].message.content

        # 反思
        reflect = llm.chat.completions.create(
            model="deepseek-chat",
            messages=[
                {
                    "role": "system",
                    "content": '评估回答质量，返回JSON（不要加```）：{"quality":"good/bad","new_query":"..."}',
                },
                {"role": "user", "content": f"问：{item['question']}\n答：{answer}"},
            ],
        )
        try:
            r = json.loads(reflect.choices[0].message.content)
            if r.get("quality") == "good":
                break
            search_query = r.get("new_query", item["question"])
            retry_count += 1
        except Exception:
            break

    judge      = _llm_judge(item["question"], item["expected_answer"], answer)
    latency_ms = round((time.time() - start) * 1000)

    # RAGAS 四维评估
    ragas = evaluator.evaluate_one(item, final_docs, answer)

    return {
        "id":               item["id"],
        "question":         item["question"],
        "expected_answer":  item["expected_answer"],
        "actual_answer":    answer[:200],
        "answer_correct":   judge["correct"],
        "judge_reason":     judge["reason"],
        "retrieval_correct": retrieved_topic == item["expected_topic"],
        "retry_count":      retry_count,
        "latency_ms":       latency_ms,
        "expected_topic":   item["expected_topic"],
        "retrieved_topic":  retrieved_topic,
        # RAGAS 四维
        "retrieval_recall":    ragas["retrieval_recall"],
        "retrieval_precision": ragas["retrieval_precision"],
        "answer_faithfulness": ragas["answer_faithfulness"],
        "answer_relevance":    ragas["answer_relevance"],
    }


def run_evaluation_stream():
    """逐题评测，每题完成后立即 yield SSE 事件（含 RAGAS 四维指标）"""
    if not db_client.has_collection(KB_COLLECTION):
        yield f"data: {json.dumps({'type': 'error', 'content': '知识库未初始化，请先运行 rebuild_kb.py'})}\n\n"
        return

    results = []
    total = len(EVAL_DATASET)

    yield f"data: {json.dumps({'type': 'eval_start', 'total': total})}\n\n"

    for item in EVAL_DATASET:
        result = _eval_one_stream(item)
        results.append(result)
        yield f"data: {json.dumps({'type': 'eval_progress', 'result': result})}\n\n"

    # 汇总指标（传统 + RAGAS 四维）
    answer_correct    = sum(1 for r in results if r["answer_correct"])
    retrieval_correct = sum(1 for r in results if r["retrieval_correct"])
    total_retries     = sum(r["retry_count"] for r in results)
    latencies         = [r["latency_ms"] for r in results]

    def _avg(key: str) -> float:
        return round(sum(r[key] for r in results) / total, 4)

    report = {
        "timestamp":      datetime.datetime.now().isoformat(),
        "total_questions": total,
        "retrieval_mode":  "hybrid (vector + BM25 + RRF + rerank)",
        "metrics": {
            # 传统指标
            "answer_accuracy":    f"{answer_correct}/{total} ({answer_correct/total*100:.1f}%)",
            "retrieval_accuracy": f"{retrieval_correct}/{total} ({retrieval_correct/total*100:.1f}%)",
            "retry_rate":         f"{total_retries}/{total} ({total_retries/total*100:.1f}%)",
            "avg_latency_ms":     round(sum(latencies) / total),
            "min_latency_ms":     min(latencies),
            "max_latency_ms":     max(latencies),
            # RAGAS 四维（平均分）
            "ragas_retrieval_recall":    _avg("retrieval_recall"),
            "ragas_retrieval_precision": _avg("retrieval_precision"),
            "ragas_answer_faithfulness": _avg("answer_faithfulness"),
            "ragas_answer_relevance":    _avg("answer_relevance"),
        },
        "details": results
    }

    # 保存 JSON 报告
    path = os.path.join(BASE_DIR, f"eval_report_{datetime.datetime.now().strftime('%Y%m%d_%H%M%S')}.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    yield f"data: {json.dumps({'type': 'eval_report', 'report': report, 'saved': os.path.basename(path)})}\n\n"
    yield f"data: {json.dumps({'type': 'done'})}\n\n"


def _llm_judge_quality(question: str, answer: str, route: str) -> dict:
    """对用户真实问题评测答案质量（无标准答案版）"""
    hint = "（该问题属于知识库查询，判断答案是否有实质内容、未说'未找到'）" if route == "kb" else ""
    resp = llm.chat.completions.create(
        model="deepseek-chat",
        messages=[
            {
                "role": "system",
                "content": (
                    f"你是评测员，判断AI回答是否好地回答了用户问题{hint}。\n"
                    "correct=true：回答切题、有实质内容。\n"
                    "correct=false：回答不相关、内容空洞、或明显说'不知道/未找到'。\n"
                    "只返回JSON（不要加```）：\n"
                    '{"correct": true/false, "reason": "一句话说明"}'
                )
            },
            {"role": "user", "content": f"问题：{question}\n回答：{answer}"}
        ]
    )
    try:
        return json.loads(resp.choices[0].message.content)
    except Exception:
        return {"correct": False, "reason": "解析失败"}


def run_custom_eval_stream(items: list):
    """对用户真实对话进行评测（直接判断已有答案，无需重新检索）"""
    total = len(items)
    yield f"data: {json.dumps({'type': 'eval_start', 'total': total})}\n\n"

    results = []
    for i, item in enumerate(items):
        judge = _llm_judge_quality(item["question"], item["answer"], item.get("route", "general"))
        result = {
            "id": item.get("id", f"U{i+1:03d}"),
            "question": item["question"],
            "actual_answer": item["answer"][:200],
            "answer_correct": judge["correct"],
            "judge_reason": judge["reason"],
            "route": item.get("route", "general"),
            "latency_ms": 0,
            "retry_count": 0,
        }
        results.append(result)
        yield f"data: {json.dumps({'type': 'eval_progress', 'result': result})}\n\n"

    correct = sum(1 for r in results if r["answer_correct"])
    report = {
        "timestamp": datetime.datetime.now().isoformat(),
        "total_questions": total,
        "metrics": {
            "answer_accuracy": f"{correct}/{total} ({correct/total*100:.1f}%)",
            "retrieval_accuracy": "N/A（用户对话模式）",
            "retry_rate": "N/A（用户对话模式）",
            "avg_latency_ms": 0,
            "min_latency_ms": 0,
            "max_latency_ms": 0,
        },
        "details": results
    }

    path = os.path.join(BASE_DIR, f"eval_report_{datetime.datetime.now().strftime('%Y%m%d_%H%M%S')}.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    yield f"data: {json.dumps({'type': 'eval_report', 'report': report, 'saved': os.path.basename(path)})}\n\n"
    yield f"data: {json.dumps({'type': 'done'})}\n\n"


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
