"""
RAG 自动评测：LLM 从知识库中采样文档 → 生成问题 → 检索回答 → 评分

流程：
  1. 从知识库随机采样 N 个文档块
  2. LLM 根据每块内容生成一个问题（保证知识库里有答案）
  3. 用 hybrid_search 检索并生成回答
  4. 评测四个维度：检索命中率 / 答案忠实度 / 答案相关性 / 拒绝准确率
  5. 统计 token 消耗和响应延迟

运行：python evaluate.py
可选参数：python evaluate.py --n 30 --no-rerank
"""
from __future__ import annotations

import argparse
import datetime
import json
import os
import random
import time

from openai import OpenAI

from kb_config import get_db_client, KB_COLLECTION
from rag_pipeline import HybridRetriever, compress_context, build_cited_prompt, RAGEvaluator

llm = OpenAI(
    api_key=os.environ.get("DEEPSEEK_API_KEY"),
    base_url="https://api.deepseek.com",
)

_BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# 供流式评测 API 使用的全局检索器实例
_hybrid_retriever = HybridRetriever(alpha=0.7, use_rerank=True, llm=llm)
_db_client = get_db_client()


# ═══════════════════════════════════════════════════════════
# 1. 采样知识库文档
# ═══════════════════════════════════════════════════════════

def sample_docs(n: int) -> list[dict]:
    """从知识库随机采样 n 个文档块（过滤太短的）。
    对有父块的子块，替换为父块文本，使问题生成与检索返回的粒度一致。"""
    client = get_db_client()
    all_docs = client.query(
        KB_COLLECTION,
        output_fields=["id", "doc_id", "text", "topic", "source_path", "parent_chunk_id"],
    )
    eligible = [d for d in all_docs if len(d.get("text", "")) >= 30]
    sampled = random.sample(eligible, min(n, len(eligible)))

    parent_ids = [d["parent_chunk_id"] for d in sampled if d.get("parent_chunk_id")]
    if parent_ids:
        parents = client.get_parents(KB_COLLECTION, parent_ids)
        for d in sampled:
            pid = d.get("parent_chunk_id")
            if pid and pid in parents:
                d["text"] = parents[pid]["text"]

    return sampled


# ═══════════════════════════════════════════════════════════
# 2. LLM 生成问题
# ═══════════════════════════════════════════════════════════

def generate_question(doc_text: str) -> tuple[str, int]:
    """根据文档内容生成一个可以被该文档回答的问题，返回 (question, tokens_used)。"""
    resp = llm.chat.completions.create(
        model="deepseek-chat",
        messages=[
            {
                "role": "system",
                "content": (
                    "根据给定文档内容，生成一个自然的中文问题，要求：\n"
                    "1. 问题的答案必须能从文档中找到\n"
                    "2. 问题要具体，不要问'这篇文章讲了什么'\n"
                    "3. 只输出问题本身，不要加任何解释"
                ),
            },
            {"role": "user", "content": f"文档内容：\n{doc_text[:600]}"},
        ],
        max_tokens=80,
    )
    question = resp.choices[0].message.content.strip()
    tokens = resp.usage.total_tokens if resp.usage else 0
    return question, tokens


# ═══════════════════════════════════════════════════════════
# 3. 检索 + 生成回答
# ═══════════════════════════════════════════════════════════

def ask(retriever: HybridRetriever, question: str) -> tuple[str, list[dict], int, int]:
    """
    检索并生成回答。
    返回：(answer, retrieved_docs, tokens_used, latency_ms)
    """
    start = time.time()

    docs = retriever.search(question, top_k=8, rerank_top_n=5)
    context = "\n\n".join(
        f"[{i+1}]【{d['doc'].get('topic','')}】\n{d['doc']['text']}"
        for i, d in enumerate(docs)
    )

    resp = llm.chat.completions.create(
        model="deepseek-chat",
        messages=[
            {
                "role": "system",
                "content": (
                    "只根据以下文档回答问题，引用时标注 [N] 编号。\n"
                    "文档有部分相关内容时尽量提炼作答；仅当文档完全不涉及该问题时，才回复：'抱歉，知识库中没有关于该问题的内容。'\n\n"
                    f"【文档】\n{context}"
                ),
            },
            {"role": "user", "content": question},
        ],
        max_tokens=300,
    )

    answer = resp.choices[0].message.content.strip()
    tokens = resp.usage.total_tokens if resp.usage else 0
    latency_ms = round((time.time() - start) * 1000)

    return answer, docs, tokens, latency_ms


# ═══════════════════════════════════════════════════════════
# 4. 评分
# ═══════════════════════════════════════════════════════════

def score(question: str, source_text: str, answer: str, retrieved_docs: list[dict]) -> tuple[dict, int]:
    """
    一次 LLM 调用同时评估三个维度，返回 (scores_dict, tokens_used)。

    - hit        : 检索结果中是否包含原始文档的内容
    - faithfulness: 答案是否完全来自检索文档（无幻觉）
    - relevance  : 答案是否切题
    """
    retrieved_texts = "\n---\n".join(d["doc"]["text"] for d in retrieved_docs)

    resp = llm.chat.completions.create(
        model="deepseek-chat",
        messages=[
            {
                "role": "system",
                "content": (
                    "你是 RAG 评测员，评估以下三个维度，只返回 JSON（不加```）：\n"
                    "{\n"
                    '  "hit_score": 0.0~1.0,       // 检索结果对原始文档核心内容的覆盖程度\n'
                    '  "faithfulness": 0.0~1.0,    // 答案内容是否完全来自检索文档，无编造\n'
                    '  "relevance": 0.0~1.0,       // 答案是否直接回答了问题\n'
                    '  "reason": "一句话说明"\n'
                    "}\n"
                    "hit_score 评分标准：完全覆盖=1.0，大部分覆盖=0.7，少量覆盖=0.4，基本未覆盖=0.1"
                ),
            },
            {
                "role": "user",
                "content": (
                    f"原始文档：\n{source_text[:400]}\n\n"
                    f"问题：{question}\n\n"
                    f"检索到的文档：\n{retrieved_texts[:1500]}\n\n"
                    f"生成的答案：\n{answer}"
                ),
            },
        ],
        max_tokens=200,
    )

    tokens = resp.usage.total_tokens if resp.usage else 0
    try:
        result = json.loads(resp.choices[0].message.content)
        hit_score    = round(float(result.get("hit_score", 0)), 3)
        faithfulness = round(float(result.get("faithfulness", 0)), 3)
        relevance    = round(float(result.get("relevance", 0)), 3)
        confidence   = round(0.2 * hit_score + 0.4 * faithfulness + 0.4 * relevance, 3)
        return {
            "hit_score":    hit_score,
            "faithfulness": faithfulness,
            "relevance":    relevance,
            "confidence":   confidence,
            "reason":       result.get("reason", ""),
        }, tokens
    except Exception:
        return {"hit_score": 0.0, "faithfulness": 0.0, "relevance": 0.0, "confidence": 0.0, "reason": "解析失败"}, tokens


# ═══════════════════════════════════════════════════════════
# 5. 单题完整流程
# ═══════════════════════════════════════════════════════════

def evaluate_one(doc: dict, retriever: HybridRetriever, idx: int, total: int) -> dict:
    print(f"  [{idx}/{total}] 生成问题...", end=" ", flush=True)

    question, t1 = generate_question(doc["text"])
    answer, retrieved_docs, t2, latency_ms = ask(retriever, question)
    scores, t3 = score(question, doc["text"], answer, retrieved_docs)

    total_tokens = t1 + t2 + t3
    refused = "知识库中没有" in answer

    print(
        f"hit={scores['hit_score']:.2f}  "
        f"faith={scores['faithfulness']:.2f}  "
        f"rel={scores['relevance']:.2f}  "
        f"conf={scores['confidence']:.2f}  "
        f"{latency_ms}ms  {total_tokens}tok"
    )

    return {
        "doc_id":       doc.get("doc_id", doc["id"]),
        "source_text":  doc["text"][:100],
        "question":     question,
        "answer":       answer[:200],
        "hit_score":    scores["hit_score"],
        "faithfulness": scores["faithfulness"],
        "relevance":    scores["relevance"],
        "confidence":   scores["confidence"],
        "refused":      refused,
        "reason":       scores["reason"],
        "latency_ms":   latency_ms,
        "total_tokens": total_tokens,
    }


# ═══════════════════════════════════════════════════════════
# 6. 汇总报告
# ═══════════════════════════════════════════════════════════

def report(results: list[dict], use_rerank: bool) -> dict:
    n = len(results)
    avg_hit_score  = sum(r["hit_score"] for r in results) / n
    faithfulness   = sum(r["faithfulness"] for r in results) / n
    relevance      = sum(r["relevance"] for r in results) / n
    avg_confidence = sum(r["confidence"] for r in results) / n
    refuse_rate    = sum(r["refused"] for r in results) / n
    avg_latency    = round(sum(r["latency_ms"] for r in results) / n)
    total_tokens   = sum(r["total_tokens"] for r in results)
    avg_tokens     = round(total_tokens / n)

    summary = {
        "timestamp":      datetime.datetime.now().isoformat(),
        "num_questions":  n,
        "use_rerank":     use_rerank,
        "metrics": {
            "avg_hit_score":    f"{avg_hit_score:.3f}",
            "faithfulness":     f"{faithfulness:.3f}",
            "relevance":        f"{relevance:.3f}",
            "avg_confidence":   f"{avg_confidence:.3f}",
            "refuse_rate":      f"{refuse_rate:.1%}",
            "avg_latency_ms":   avg_latency,
            "total_tokens":     total_tokens,
            "avg_tokens_per_q": avg_tokens,
        },
        "details": results,
    }

    print("\n" + "=" * 54)
    print("  评测报告")
    print("=" * 54)
    print(f"  题数:          {n} 题（自动生成）")
    print(f"  Rerank:        {'开启' if use_rerank else '关闭'}")
    print()
    print(f"  检索覆盖度:    {avg_hit_score:.3f}  （检索结果对原文的覆盖程度，1.0 最好）")
    print(f"  答案忠实度:    {faithfulness:.3f}  （无幻觉程度，1.0 最好）")
    print(f"  答案相关性:    {relevance:.3f}  （切题程度，1.0 最好）")
    print(f"  综合置信度:    {avg_confidence:.3f}  （0.2×hit + 0.4×faith + 0.4×rel，1.0 最好）")
    print(f"  错误拒绝率:    {refuse_rate:.1%}    （有答案却说没有，越低越好）")
    print()
    print(f"  平均延迟:      {avg_latency} ms")
    print(f"  总 Token 消耗: {total_tokens}")
    print(f"  平均每题 Token:{avg_tokens}")
    print("=" * 54)

    bad = [r for r in results if r["confidence"] < 0.3]
    if bad:
        print(f"\n  需关注的题目（置信度 < 0.3，共 {len(bad)} 题）:")
        for r in bad:
            print(f"  Q: {r['question']}")
            print(f"     hit={r['hit_score']:.2f}  faith={r['faithfulness']:.2f}  rel={r['relevance']:.2f}  conf={r['confidence']:.2f}  {r['reason']}")

    return summary


# ═══════════════════════════════════════════════════════════
# 评测数据集（由 app.py 使用，用于内置评测）
# ═══════════════════════════════════════════════════════════

EVAL_DATASET = []  # 占位符：在实际评测时由前端自定义或从知识库采样生成

# ═══════════════════════════════════════════════════════════
# 流式评测 API（供 app.py /evaluate 路由调用）
# ═══════════════════════════════════════════════════════════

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
        docs = _hybrid_retriever.search(search_query, top_k=8, rerank_top_n=5)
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
    if not _db_client.has_collection(KB_COLLECTION):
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
    path = os.path.join(_BASE_DIR, f"eval_report_{datetime.datetime.now().strftime('%Y%m%d_%H%M%S')}.json")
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

    path = os.path.join(_BASE_DIR, f"eval_report_{datetime.datetime.now().strftime('%Y%m%d_%H%M%S')}.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    yield f"data: {json.dumps({'type': 'eval_report', 'report': report, 'saved': os.path.basename(path)})}\n\n"
    yield f"data: {json.dumps({'type': 'done'})}\n\n"


# ═══════════════════════════════════════════════════════════
# 主程序
# ═══════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--n",         type=int,  default=20,   help="评测题数（默认 20）")
    parser.add_argument("--no-rerank", action="store_true",     help="关闭 Rerank（更快）")
    parser.add_argument("--seed",      type=int,  default=42,   help="随机种子")
    args = parser.parse_args()

    random.seed(args.seed)
    use_rerank = not args.no_rerank

    client = get_db_client()
    if not client.has_collection(KB_COLLECTION):
        print("知识库未初始化，请先运行 rebuild_kb.py 或 import_belle.py")
        return

    stats = client.get_collection_stats(KB_COLLECTION)
    print(f"知识库共 {stats['row_count']} 条，随机采样 {args.n} 题评测")
    print(f"Rerank: {'开启' if use_rerank else '关闭（--no-rerank）'}")
    print("-" * 54)

    retriever = HybridRetriever(alpha=0.7, use_rerank=use_rerank)
    docs = sample_docs(args.n)

    results = []
    for i, doc in enumerate(docs, 1):
        result = evaluate_one(doc, retriever, i, args.n)
        results.append(result)

    summary = report(results, use_rerank)

    os.makedirs("eval_report", exist_ok=True)
    folder = "eval_report"
    filename = f"eval_report_{datetime.datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
    path = os.path.join(folder, filename)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print(f"\n  报告已保存: {path}")


if __name__ == "__main__":
    main()
