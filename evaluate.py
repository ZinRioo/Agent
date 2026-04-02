"""
企业智能知识库 - 自动评测模块
评测维度：
  1. 答案准确率：LLM 语义判断（非关键词匹配）
  2. 检索准确率：是否命中正确文档
  3. 响应延迟：端到端耗时
  4. 重试率：反思机制触发比例

运行：python evaluate.py
"""
import os
import sys
import json
import time
import datetime
from openai import OpenAI
from kb_config import get_milvus_client, search_kb_milvus, KB_COLLECTION

llm = OpenAI(
    api_key=os.environ.get("DEEPSEEK_API_KEY"),
    base_url="https://api.deepseek.com"
)

milvus_client = get_milvus_client()
kb_ready = milvus_client.has_collection(KB_COLLECTION)


# ── 评测数据集 ────────────────────────────────────────────
# relevant_doc_ids: 该题应命中的父文档 ID，用于计算检索召回率和精确率
EVAL_DATASET = [
    {
        "id": "Q001",
        "question": "出差住宿费最多报多少？",
        "expected_answer": "国内出差住宿费不超过500元每天",
        "expected_topic": "报销",
        "relevant_doc_ids": ["doc1"],
    },
    {
        "id": "Q002",
        "question": "工作满3年有多少天年假？",
        "expected_answer": "工作满3年享有10天年假",
        "expected_topic": "假期",
        "relevant_doc_ids": ["doc2"],
    },
    {
        "id": "Q003",
        "question": "代码单元测试覆盖率要求是多少？",
        "expected_answer": "单元测试覆盖率不低于80%",
        "expected_topic": "规范",
        "relevant_doc_ids": ["doc3"],
    },
    {
        "id": "Q004",
        "question": "周五下午可以发布代码吗？",
        "expected_answer": "不可以，禁止周五下午发布",
        "expected_topic": "部署",
        "relevant_doc_ids": ["doc4"],
    },
    {
        "id": "Q005",
        "question": "绩效S级年终奖系数是多少？",
        "expected_answer": "绩效S级系数为2.0",
        "expected_topic": "绩效",
        "relevant_doc_ids": ["doc5"],
    },
    {
        "id": "Q006",
        "question": "餐费报销上限是多少？",
        "expected_answer": "餐费不超过100元每天",
        "expected_topic": "报销",
        "relevant_doc_ids": ["doc1"],
    },
    {
        "id": "Q007",
        "question": "生产环境发布需要谁审批？",
        "expected_answer": "生产环境发布需要技术负责人审批",
        "expected_topic": "部署",
        "relevant_doc_ids": ["doc4"],
    },
    {
        "id": "Q008",
        "question": "绩效C级需要做什么？",
        "expected_answer": "绩效C级需要制定改进计划",
        "expected_topic": "绩效",
        "relevant_doc_ids": ["doc5"],
    },
]


# ── LLM 语义评测 ──────────────────────────────────────────
def llm_judge(question: str, expected: str, actual: str) -> dict:
    """用 LLM 判断实际答案语义是否正确，返回 {"correct": bool, "reason": str}"""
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
                "content": (
                    f"问题：{question}\n"
                    f"标准答案：{expected}\n"
                    f"实际答案：{actual}"
                )
            }
        ]
    )
    try:
        return json.loads(resp.choices[0].message.content)
    except Exception:
        return {"correct": False, "reason": "解析失败"}


# ── 带反思的 RAG 问答（被测函数）────────────────────────────
def ask_with_reflection(question: str) -> dict:
    start = time.time()
    search_query = question
    retry_count = 0
    retrieved_topic = "无"
    answer = ""

    for _ in range(3):
        hits, docs = search_kb_milvus(milvus_client, search_query, top_k=2)
        retrieved_topic = hits[0]["entity"]["topic"] if hits else "无"

        resp = llm.chat.completions.create(
            model="deepseek-chat",
            messages=[
                {
                    "role": "system",
                    "content": f"只根据文档回答，没有答案说'未找到'。\n【文档】\n{docs}"
                },
                {"role": "user", "content": question}
            ]
        )
        answer = resp.choices[0].message.content

        reflect = llm.chat.completions.create(
            model="deepseek-chat",
            messages=[
                {
                    "role": "system",
                    "content": '评估回答质量，返回JSON（不要加```）：{"quality":"good/bad","new_query":"..."}'
                },
                {"role": "user", "content": f"问：{question}\n答：{answer}"}
            ]
        )
        try:
            r = json.loads(reflect.choices[0].message.content)
            if r.get("quality") == "good":
                break
            search_query = r.get("new_query", question)
            retry_count += 1
        except Exception:
            break

    return {
        "answer": answer,
        "retrieved_topic": retrieved_topic,
        "retry_count": retry_count,
        "latency_ms": round((time.time() - start) * 1000)
    }


# ── 单题评测 ──────────────────────────────────────────────
def evaluate_one(item: dict) -> dict:
    print(f"  评测 {item['id']}: {item['question'][:25]}...")

    result = ask_with_reflection(item["question"])
    judge = llm_judge(item["question"], item["expected_answer"], result["answer"])
    retrieval_correct = result["retrieved_topic"] == item["expected_topic"]

    status_ans = "✓" if judge["correct"] else "✗"
    status_ret = "✓" if retrieval_correct else "✗"
    print(f"    答案{status_ans} 检索{status_ret} 重试{result['retry_count']}次 "
          f"{result['latency_ms']}ms | {judge['reason'][:40]}")

    return {
        "id": item["id"],
        "question": item["question"],
        "expected_answer": item["expected_answer"],
        "actual_answer": result["answer"][:200],
        "answer_correct": judge["correct"],
        "judge_reason": judge["reason"],
        "retrieval_correct": retrieval_correct,
        "retry_count": result["retry_count"],
        "latency_ms": result["latency_ms"],
        "expected_topic": item["expected_topic"],
        "retrieved_topic": result["retrieved_topic"],
    }


# ── 生成报告 ──────────────────────────────────────────────
def generate_report(results: list) -> dict:
    total             = len(results)
    answer_correct    = sum(1 for r in results if r["answer_correct"])
    retrieval_correct = sum(1 for r in results if r["retrieval_correct"])
    total_retries     = sum(r["retry_count"] for r in results)
    latencies         = [r["latency_ms"] for r in results]

    return {
        "timestamp": datetime.datetime.now().isoformat(),
        "eval_method": "LLM语义评测",
        "total_questions": total,
        "metrics": {
            "answer_accuracy":    f"{answer_correct}/{total} ({answer_correct/total*100:.1f}%)",
            "retrieval_accuracy": f"{retrieval_correct}/{total} ({retrieval_correct/total*100:.1f}%)",
            "retry_rate":         f"{total_retries}/{total} ({total_retries/total*100:.1f}%)",
            "avg_latency_ms":     round(sum(latencies) / total),
            "min_latency_ms":     min(latencies),
            "max_latency_ms":     max(latencies),
        },
        "details": results
    }


def print_report(report: dict):
    m = report["metrics"]
    print("\n" + "=" * 52)
    print("  评测报告（LLM 语义评测）")
    print("=" * 52)
    print(f"  评测时间:     {report['timestamp'][:19]}")
    print(f"  评测方式:     {report['eval_method']}")
    print(f"  评测题数:     {report['total_questions']} 题")
    print()
    print(f"  答案准确率:   {m['answer_accuracy']}")
    print(f"  检索准确率:   {m['retrieval_accuracy']}")
    print(f"  反思触发率:   {m['retry_rate']}")
    print()
    print(f"  平均响应延迟: {m['avg_latency_ms']} ms")
    print(f"  最快响应:     {m['min_latency_ms']} ms")
    print(f"  最慢响应:     {m['max_latency_ms']} ms")
    print("=" * 52)

    failed = [r for r in report["details"] if not r["answer_correct"]]
    if failed:
        print(f"\n  答案有误的题（{len(failed)} 题）:")
        for r in failed:
            print(f"  [{r['id']}] {r['question']}")
            print(f"       标准答案: {r['expected_answer']}")
            print(f"       实际答案: {r['actual_answer'][:80]}...")
            print(f"       原因:     {r['judge_reason']}")
    else:
        print("\n  所有题目答案正确！")


# ── 主程序 ────────────────────────────────────────────────
if __name__ == "__main__":
    if not kb_ready:
        print("知识库未初始化，请先运行 rebuild_kb.py")
        sys.exit(1)

    # ── 传统评测（向量检索 + LLM 语义评分）────────────────────
    print(f"开始传统评测，共 {len(EVAL_DATASET)} 题（LLM 语义评测）...")
    print("-" * 52)

    results = [evaluate_one(item) for item in EVAL_DATASET]
    report  = generate_report(results)
    print_report(report)

    # ── RAGAS 四维评测（混合检索 + 召回率/精确率/忠实度/相关性）──
    print("\n" + "=" * 52)
    print("  RAGAS 四维评测（混合检索 + 上下文压缩）")
    print("=" * 52)
    print("  ① 检索召回率  (Retrieval Recall)")
    print("  ② 检索精确率  (Retrieval Precision)")
    print("  ③ 答案忠实度  (Answer Faithfulness) — 无幻觉")
    print("  ④ 答案相关性  (Answer Relevance)   — 切题程度")
    print("-" * 52)

    from rag_pipeline import HybridRetriever, RAGEvaluator

    retriever = HybridRetriever(alpha=0.7, use_rerank=True)
    evaluator = RAGEvaluator(llm)
    ragas     = evaluator.evaluate_dataset(EVAL_DATASET, retriever, llm)

    if ragas:
        print("\n── RAGAS 汇总 ──────────────────────────────────────")
        print(f"  检索召回率  (Recall)      : {ragas['retrieval_recall']:.4f}"
              f"  ({ragas['retrieval_recall']*100:.1f}%)")
        print(f"  检索精确率  (Precision)   : {ragas['retrieval_precision']:.4f}"
              f"  ({ragas['retrieval_precision']*100:.1f}%)")
        print(f"  答案忠实度  (Faithfulness): {ragas['answer_faithfulness']:.4f}"
              f"  ({ragas['answer_faithfulness']*100:.1f}%)")
        print(f"  答案相关性  (Relevance)   : {ragas['answer_relevance']:.4f}"
              f"  ({ragas['answer_relevance']*100:.1f}%)")
        print("=" * 52)

        report["ragas_metrics"] = {
            k: v for k, v in ragas.items() if k != "details"
        }

    # 保存合并报告
    path = f"eval_report_{datetime.datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
    with open(path, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    print(f"\n  报告已保存: {path}")
