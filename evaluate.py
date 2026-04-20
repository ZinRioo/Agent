"""
RAG 自动评测：LLM 从知识库中采样文档 → 生成问题 → 检索回答 → 评分

流程：
  1. 从 FAISS 随机采样 N 个文档块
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
from rag_pipeline import HybridRetriever

llm = OpenAI(
    api_key=os.environ.get("DEEPSEEK_API_KEY"),
    base_url="https://api.deepseek.com",
)


# ═══════════════════════════════════════════════════════════
# 1. 采样知识库文档
# ═══════════════════════════════════════════════════════════

def sample_docs(n: int) -> list[dict]:
    """从 FAISS 随机采样 n 个文档块（过滤太短的）。"""
    client = get_db_client()
    all_docs = client.query(KB_COLLECTION, output_fields=["id", "doc_id", "text", "topic", "source_path"])
    eligible = [d for d in all_docs if len(d.get("text", "")) >= 30]
    return random.sample(eligible, min(n, len(eligible)))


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

    docs = retriever.search(question, top_k=5, rerank_top_n=3)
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
                    "若文档中没有相关内容，回复：'抱歉，知识库中没有关于该问题的内容。'\n\n"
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
                    '  "hit": true/false,          // 检索结果中是否包含了原始文档的核心内容\n'
                    '  "faithfulness": 0.0~1.0,    // 答案内容是否完全来自检索文档，无编造\n'
                    '  "relevance": 0.0~1.0,       // 答案是否直接回答了问题\n'
                    '  "reason": "一句话说明"\n'
                    "}"
                ),
            },
            {
                "role": "user",
                "content": (
                    f"原始文档：\n{source_text[:400]}\n\n"
                    f"问题：{question}\n\n"
                    f"检索到的文档：\n{retrieved_texts[:800]}\n\n"
                    f"生成的答案：\n{answer}"
                ),
            },
        ],
        max_tokens=200,
    )

    tokens = resp.usage.total_tokens if resp.usage else 0
    try:
        result = json.loads(resp.choices[0].message.content)
        return {
            "hit":          bool(result.get("hit", False)),
            "faithfulness": round(float(result.get("faithfulness", 0)), 3),
            "relevance":    round(float(result.get("relevance", 0)), 3),
            "reason":       result.get("reason", ""),
        }, tokens
    except Exception:
        return {"hit": False, "faithfulness": 0.0, "relevance": 0.0, "reason": "解析失败"}, tokens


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
        f"hit={'✓' if scores['hit'] else '✗'}  "
        f"faith={scores['faithfulness']:.2f}  "
        f"rel={scores['relevance']:.2f}  "
        f"{latency_ms}ms  {total_tokens}tok"
    )

    return {
        "doc_id":       doc.get("doc_id", doc["id"]),
        "source_text":  doc["text"][:100],
        "question":     question,
        "answer":       answer[:200],
        "hit":          scores["hit"],
        "faithfulness": scores["faithfulness"],
        "relevance":    scores["relevance"],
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
    hit_rate      = sum(r["hit"] for r in results) / n
    faithfulness  = sum(r["faithfulness"] for r in results) / n
    relevance     = sum(r["relevance"] for r in results) / n
    refuse_rate   = sum(r["refused"] for r in results) / n
    avg_latency   = round(sum(r["latency_ms"] for r in results) / n)
    total_tokens  = sum(r["total_tokens"] for r in results)
    avg_tokens    = round(total_tokens / n)

    summary = {
        "timestamp":      datetime.datetime.now().isoformat(),
        "num_questions":  n,
        "use_rerank":     use_rerank,
        "metrics": {
            "hit_rate":         f"{hit_rate:.1%}",
            "faithfulness":     f"{faithfulness:.3f}",
            "relevance":        f"{relevance:.3f}",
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
    print(f"  检索命中率:    {hit_rate:.1%}    （原始文档被检索到的比例）")
    print(f"  答案忠实度:    {faithfulness:.3f}  （无幻觉程度，1.0 最好）")
    print(f"  答案相关性:    {relevance:.3f}  （切题程度，1.0 最好）")
    print(f"  错误拒绝率:    {refuse_rate:.1%}    （有答案却说没有，越低越好）")
    print()
    print(f"  平均延迟:      {avg_latency} ms")
    print(f"  总 Token 消耗: {total_tokens}")
    print(f"  平均每题 Token:{avg_tokens}")
    print("=" * 54)

    bad = [r for r in results if not r["hit"] or r["faithfulness"] < 0.5]
    if bad:
        print(f"\n  需关注的题目（{len(bad)} 题）:")
        for r in bad:
            print(f"  Q: {r['question']}")
            print(f"     hit={r['hit']}  faith={r['faithfulness']}  {r['reason']}")

    return summary


# ═══════════════════════════════════════════════════════════
# 评测数据集（由 app.py 使用，用于内置评测）
# ═══════════════════════════════════════════════════════════

EVAL_DATASET = []  # 占位符：在实际评测时由前端自定义或从知识库采样生成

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
