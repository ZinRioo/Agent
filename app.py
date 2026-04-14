"""
企业智能知识库问答 Agent 系统
整合：多Agent路由 / RAG检索 / 长期记忆 / 反思纠错 / 流式输出

启动：python -m uvicorn app:app --reload --port 8000
"""
import os
import json
import time
import datetime
from openai import OpenAI
from fastapi import Depends, FastAPI, Header, HTTPException
from fastapi.staticfiles import StaticFiles
from fastapi.responses import StreamingResponse, JSONResponse, FileResponse
from pydantic import BaseModel
from kb_config import (
    get_milvus_client, embed, ensure_mem_collection,
    KB_COLLECTION, MEM_COLLECTION, search_kb_milvus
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

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
APP_API_KEY = os.environ.get("APP_API_KEY", "").strip()
milvus_client = get_milvus_client()
ensure_mem_collection(milvus_client)

# 混合检索器（全局单例，懒加载 Reranker 权重）
hybrid_retriever = HybridRetriever(alpha=0.7, use_rerank=True)

app = FastAPI(title="企业智能问答 Agent")
app.mount("/static", StaticFiles(directory=os.path.join(BASE_DIR, "static")), name="static")


def require_api_key(x_api_key: str | None = Header(default=None)):
    if not APP_API_KEY:
        return
    if x_api_key != APP_API_KEY:
        raise HTTPException(status_code=401, detail="Invalid API key")


# ── 核心功能模块 ──────────────────────────────────────────

def search_kb(query: str, top_k: int = 3) -> str:
    """RAG 检索：在知识库中搜索相关文档"""
    _, docs_str = search_kb_milvus(milvus_client, query, top_k)
    return docs_str


def save_memory(content: str) -> str:
    """保存信息到长期记忆"""
    mem_id = f"mem_{datetime.datetime.now().strftime('%Y%m%d%H%M%S%f')}"
    vec = embed([content])[0]
    milvus_client.insert(MEM_COLLECTION, [{
        "id": mem_id,
        "vector": vec,
        "text": content,
        "created_at": datetime.datetime.now().isoformat()
    }])
    return content


def get_memories(query: str, top_k: int = 3) -> str:
    """从长期记忆中检索相关信息"""
    stats = milvus_client.get_collection_stats(MEM_COLLECTION)
    if stats["row_count"] == 0:
        return ""
    vec = embed([query])[0]
    results = milvus_client.search(
        MEM_COLLECTION, [vec],
        limit=min(top_k, stats["row_count"]),
        output_fields=["text", "created_at"]
    )
    hits = results[0] if results else []
    if not hits:
        return ""
    return "\n".join([
        f"[{h['entity']['created_at'][:10]}] {h['entity']['text']}"
        for h in hits
    ])


def hybrid_search(query: str, top_k: int = 5, rerank_top_n: int = 3) -> list:
    """Run the hybrid retriever and return ranked document chunks."""
    return hybrid_retriever.search(query, top_k=top_k, rerank_top_n=rerank_top_n)


TOOL_REGISTRY = {
    "search_kb": search_kb,
    "save_memory": save_memory,
    "get_memories": get_memories,
    "hybrid_search": hybrid_search,
}


def call_tool(tool_name: str, **kwargs):
    tool = TOOL_REGISTRY[tool_name]
    return tool(**kwargs)


def route_skill(user_input: str) -> str:
    """Route the user request to a registered skill."""
    skill_names = {skill.name for skill in list_skills()}
    skill_options = "\n".join(
        f"{skill.name}: {skill.description}" for skill in list_skills()
    )
    resp = llm.chat.completions.create(
        model="deepseek-chat",
        messages=[
            {
                "role": "system",
                "content": (
                    "选择最合适的技能名，只返回技能名本身。\n"
                    f"{skill_options}\n"
                    "如果用户在问公司制度、流程、规范、报销、假期、部署、绩效等，用 kb。\n"
                    "如果用户在提供个人信息、偏好、待办，或追问之前说过的内容，用 memory。\n"
                    "其余开放式问题用 general。"
                ),
            },
            {"role": "user", "content": user_input},
        ],
    )
    skill_name = resp.choices[0].message.content.strip().lower()
    return skill_name if skill_name in skill_names else "general"


def get_route(user_input: str) -> str:
    """意图识别：判断问题路由到哪个 Agent"""
    resp = llm.chat.completions.create(
        model="deepseek-chat",
        messages=[
            {
                "role": "system",
                "content": (
                    "判断用户问题类型，只返回以下之一：\n"
                    "kb：涉及公司内部政策、规范、报销、假期、部署、绩效等\n"
                    "memory：用户提供个人信息，或询问之前说过的内容\n"
                    "general：其他普通问题\n"
                    "只返回一个词。"
                )
            },
            {"role": "user", "content": user_input}
        ]
    )
    route = resp.choices[0].message.content.strip().lower()
    return route if route in ("kb", "memory", "general") else "general"


def kb_answer_with_reflection(user_input: str):
    """
    知识库问答优化版：混合检索 + 上下文压缩 + 引用溯源 + 反思纠错

    生成器 yield (event_type, content)：
        "tool"    : 工具调用提示文字
        "sources" : list[dict]，引用来源列表（先于 text 发出）
        "text"    : 答案 token（批量，非逐 token，确保 sources 先到达前端）
        "retry"   : 检索策略调整提示
    """
    search_query = user_input
    max_retries  = 3

    for attempt in range(max_retries):
        if attempt > 0:
            yield "tool", f"第{attempt+1}次检索：{search_query}"

        # ── 1. 混合检索（向量 + BM25 + RRF + Rerank）──────────────
        docs = call_tool("hybrid_search", query=search_query, top_k=5, rerank_top_n=3)

        if not docs:
            yield "text", "文档中未找到相关信息"
            return

        # ── 2. 上下文压缩（提取相关句子，降低 token 消耗）──────────
        compressed_ctx, sources = compress_context(llm, user_input, docs)
        if not compressed_ctx:
            compressed_ctx = "\n".join(d["doc"]["text"] for d in docs)

        # ── 3. 流式生成（带 [N] 引用标注）──────────────────────────
        messages = build_cited_prompt(user_input, compressed_ctx)
        stream = llm.chat.completions.create(
            model="deepseek-chat",
            messages=messages,
            stream=True,
        )

        full_answer  = ""
        token_buffer = []
        for chunk in stream:
            delta = chunk.choices[0].delta.content or ""
            if delta:
                full_answer += delta
                token_buffer.append(delta)

        # ── 4. 反思：判断答案质量 ────────────────────────────────────
        reflect = llm.chat.completions.create(
            model="deepseek-chat",
            messages=[
                {
                    "role": "system",
                    "content": (
                        "评估回答质量，返回JSON（不要加```）：\n"
                        '{"quality":"good/bad","new_query":"..."}\n'
                        "quality=bad：回答包含'未找到'或内容不相关时。"
                    ),
                },
                {"role": "user", "content": f"问：{user_input}\n答：{full_answer}"},
            ],
        )

        try:
            r = json.loads(reflect.choices[0].message.content)
            if r.get("quality") == "good":
                # 先发引用来源，再发答案文本
                yield "sources", sources
                yield "text", full_answer
                return
            search_query = r.get("new_query", user_input)
            yield "retry", "检索策略调整中..."
        except Exception:
            yield "sources", sources
            yield "text", full_answer
            return

    # 超过最大重试次数，输出最后一次结果
    yield "sources", sources
    yield "text", full_answer


# ── 流式 Agent 主处理 ─────────────────────────────────────

def emit_event(event_type: str, **payload):
    body = {"type": event_type, **payload}
    return f"data: {json.dumps(body)}\n\n"


def run_memory_skill_stream(user_input: str):
    skill = get_skill("memory")
    existing = call_tool("get_memories", query=user_input)
    system = (
        f"{skill.system_prompt}\n\n"
        f"【已有记忆】\n{existing if existing else '暂无'}\n\n"
        "如果用户在提供需要跨会话保留的信息，先输出“保存记忆: <内容>”。\n"
        "如果用户是在查询之前说过的内容，直接基于记忆回答。"
    )

    stream = llm.chat.completions.create(
        model="deepseek-chat",
        messages=[
            {"role": "system", "content": system},
            {"role": "user", "content": user_input},
        ],
        stream=True,
    )

    full_answer = ""
    for chunk in stream:
        delta = chunk.choices[0].delta.content or ""
        if delta:
            full_answer += delta
            yield emit_event("text", content=delta)

    if full_answer.startswith("保存记忆:"):
        content = full_answer.replace("保存记忆:", "", 1).strip()
        if content:
            saved = call_tool("save_memory", content=content)
            yield emit_event("tool", content=f"已保存记忆: {saved}")


def run_general_skill_stream(user_input: str):
    skill = get_skill("general")
    memories = call_tool("get_memories", query=user_input)
    system = skill.system_prompt
    if memories:
        system += f"\n\n【用户记忆】\n{memories}"

    stream = llm.chat.completions.create(
        model="deepseek-chat",
        messages=[
            {"role": "system", "content": system},
            {"role": "user", "content": user_input},
        ],
        stream=True,
    )

    for chunk in stream:
        delta = chunk.choices[0].delta.content or ""
        if delta:
            yield emit_event("text", content=delta)


def run_external_skill_stream(user_input: str, skill):
    adapter = skill.adapter
    if adapter != "mcp_stdio":
        yield emit_event("tool", content=f"Unsupported external adapter: {adapter}")
        yield emit_event("text", content="外部技能适配器未实现。")
        return

    config = skill.adapter_config or {}
    tool_label = ", ".join(skill.allowed_tools) if skill.allowed_tools else "external tool"
    yield emit_event("tool", content=f"调用外部技能: {tool_label}")

    try:
        result = call_mcp_tool(config, user_input)
    except Exception as exc:
        yield emit_event("tool", content=f"外部技能调用失败: {exc}")
        yield emit_event("text", content="外部技能调用失败，请检查 MCP server 配置。")
        return

    if result:
        yield emit_event("text", content=result)
    else:
        yield emit_event("text", content="外部技能未返回结果。")


def run_agent_stream(user_input: str):
    """完整 Agent 流程的流式生成器"""

    # 1. 意图识别
    route = get_route(user_input)
    route_label = {"kb": "知识库", "memory": "记忆管理", "general": "通用"}[route]
    yield f"data: {json.dumps({'type': 'route', 'content': route_label})}\n\n"

    # 2. 知识库 Agent（混合检索 + 压缩 + 引用 + 反思纠错）
    if route == "kb":
        yield f"data: {json.dumps({'type': 'tool', 'content': '混合检索知识库（向量+BM25+Rerank）...'})}\n\n"

        for event_type, content in kb_answer_with_reflection(user_input):
            if event_type == "text":
                yield f"data: {json.dumps({'type': 'text', 'content': content})}\n\n"
            elif event_type == "sources":
                # 引用溯源事件：前端可据此渲染来源面板
                yield f"data: {json.dumps({'type': 'sources', 'sources': content})}\n\n"
            elif event_type in ("tool", "retry"):
                yield f"data: {json.dumps({'type': 'tool', 'content': content})}\n\n"

    # 3. 记忆 Agent
    elif route == "memory":
        existing = get_memories(user_input)
        system = (
            "你负责管理用户记忆。\n"
            f"【已有记忆】\n{existing if existing else '暂无'}\n\n"
            "如果用户提供新信息，提取核心内容后以'保存记忆:'开头返回。"
            "否则直接根据记忆回答。"
        )

        stream = llm.chat.completions.create(
            model="deepseek-chat",
            messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": user_input}
            ],
            stream=True
        )

        full_answer = ""
        for chunk in stream:
            delta = chunk.choices[0].delta.content or ""
            if delta:
                full_answer += delta
                yield f"data: {json.dumps({'type': 'text', 'content': delta})}\n\n"

        # 保存新记忆
        if full_answer.startswith("保存记忆:"):
            content = full_answer.replace("保存记忆:", "").strip()
            saved = save_memory(content)
            yield f"data: {json.dumps({'type': 'tool', 'content': f'已记住：{saved}'})}\n\n"

    # 4. 通用 Agent（注入历史记忆做个性化回答）
    else:
        memories = get_memories(user_input)
        system = "你是一个通用助手，回答简洁，用中文。"
        if memories:
            system += f"\n\n【关于用户你知道】\n{memories}"

        stream = llm.chat.completions.create(
            model="deepseek-chat",
            messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": user_input}
            ],
            stream=True
        )

        for chunk in stream:
            delta = chunk.choices[0].delta.content or ""
            if delta:
                yield f"data: {json.dumps({'type': 'text', 'content': delta})}\n\n"

    yield f"data: {json.dumps({'type': 'done'})}\n\n"


# ── API 路由 ─────────────────────────────────────────────

# 对话记录（内存，最多保留 100 条）
def run_agent_stream_v2(user_input: str):
    """Skill-based agent stream with explicit router + skill + tool stages."""
    skill_name = route_skill(user_input)
    skill = get_skill(skill_name)

    yield emit_event("route", content=skill.label)
    yield emit_event(
        "skill",
        content=skill.name,
        tools=list(skill.allowed_tools),
        source=skill.source,
    )

    if skill_name == "kb":
        yield emit_event("tool", content="调用 hybrid_search 检索知识库")
        for event_type, content in kb_answer_with_reflection(user_input):
            if event_type == "text":
                yield emit_event("text", content=content)
            elif event_type == "sources":
                yield emit_event("sources", sources=content)
            elif event_type in ("tool", "retry"):
                yield emit_event("tool", content=content)
    elif skill_name == "memory":
        for event in run_memory_skill_stream(user_input):
            yield event
    elif skill.source == "external":
        for event in run_external_skill_stream(user_input, skill):
            yield event
    else:
        for event in run_general_skill_stream(user_input):
            yield event

    yield emit_event("done")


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


@app.get("/")
async def index():
    return FileResponse(os.path.join(BASE_DIR, "static", "index.html"))


@app.post("/chat")
async def chat(req: ChatRequest, _: None = Depends(require_api_key)):
    return StreamingResponse(
        run_agent_stream_v2(req.message),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"}
    )


@app.post("/chat-logs")
async def add_chat_log(req: ChatLogRequest, _: None = Depends(require_api_key)):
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
async def get_chat_logs(_: None = Depends(require_api_key)):
    return JSONResponse({"logs": list(reversed(chat_log))})


@app.delete("/chat-logs")
async def clear_chat_logs(_: None = Depends(require_api_key)):
    chat_log.clear()
    return JSONResponse({"status": "cleared"})


@app.get("/memories")
async def list_memories(_: None = Depends(require_api_key)):
    stats = milvus_client.get_collection_stats(MEM_COLLECTION)
    if stats["row_count"] == 0:
        return JSONResponse({"memories": []})
    results = milvus_client.query(
        MEM_COLLECTION, filter='id != ""',
        output_fields=["id", "text", "created_at"]
    )
    memories = sorted([
        {"id": r["id"], "content": r["text"], "date": r["created_at"][:10]}
        for r in results
    ], key=lambda x: x["date"], reverse=True)
    return JSONResponse({"memories": memories})


@app.delete("/memories")
async def clear_memories(_: None = Depends(require_api_key)):
    results = milvus_client.query(MEM_COLLECTION, filter='id != ""', output_fields=["id"])
    ids = [r["id"] for r in results]
    if ids:
        milvus_client.delete(MEM_COLLECTION, ids=ids)
    return JSONResponse({"status": "cleared"})


@app.get("/health")
async def health():
    kb_ready = milvus_client.has_collection(KB_COLLECTION)
    mem_count = milvus_client.get_collection_stats(MEM_COLLECTION)["row_count"]
    return JSONResponse({
        "status": "ok",
        "kb_ready": kb_ready,
        "memory_count": mem_count
    })


@app.get("/auth-status")
async def auth_status():
    return JSONResponse({"enabled": bool(APP_API_KEY)})


@app.get("/skills")
async def get_skills(_: None = Depends(require_api_key)):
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
        docs = hybrid_retriever.search(search_query, top_k=5, rerank_top_n=3)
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
    if not milvus_client.has_collection(KB_COLLECTION):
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
async def evaluate(req: EvalRequest, _: None = Depends(require_api_key)):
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
