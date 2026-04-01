"""
Demo 11: 自动评测模块（LLM 语义评测版）
目标：量化系统性能，生成可放进简历的指标数据

评测维度：
  1. 答案准确率：LLM 判断语义是否正确（替代关键词匹配）
  2. 检索准确率：是否命中正确文档
  3. 响应延迟：端到端耗时
  4. 重试率：反思机制触发比例

LLM 评测 vs 关键词评测：
  关键词："禁止"和"不"都要命中 → 误判正确答案
  LLM：理解"周五下午禁止发布"语义上等于"不可以" → 正确判定
"""
import os
import sys
import json
import time
import datetime
import chromadb
from openai import OpenAI
from kb_config import get_kb_collection

llm = OpenAI(
    api_key=os.environ.get("DEEPSEEK_API_KEY"),
    base_url="https://api.deepseek.com"
)

try:
    kb_collection = get_kb_collection()
except:
    kb_collection = None


# ── 评测数据集（问题 + 标准答案 + 期望命中文档）────────────
# 现在用自然语言写标准答案，让 LLM 来判断语义是否一致
EVAL_DATASET = [
    {
        "id": "Q001",
        "question": "出差住宿费最多报多少？",
        "expected_answer": "国内出差住宿费不超过500元每天",
        "expected_topic": "报销"
    },
    {
        "id": "Q002",
        "question": "工作满3年有多少天年假？",
        "expected_answer": "工作满3年享有10天年假",
        "expected_topic": "假期"
    },
    {
        "id": "Q003",
        "question": "代码单元测试覆盖率要求是多少？",
        "expected_answer": "单元测试覆盖率不低于80%",
        "expected_topic": "规范"
    },
    {
        "id": "Q004",
        "question": "周五下午可以发布代码吗？",
        "expected_answer": "不可以，禁止周五下午发布",
        "expected_topic": "部署"
    },
    {
        "id": "Q005",
        "question": "绩效S级年终奖系数是多少？",
        "expected_answer": "绩效S级系数为2.0",
        "expected_topic": "绩效"
    },
    {
        "id": "Q006",
        "question": "餐费报销上限是多少？",
        "expected_answer": "餐费不超过100元每天",
        "expected_topic": "报销"
    },
    {
        "id": "Q007",
        "question": "生产环境发布需要谁审批？",
        "expected_answer": "生产环境发布需要技术负责人审批",
        "expected_topic": "部署"
    },
    {
        "id": "Q008",
        "question": "绩效C级需要做什么？",
        "expected_answer": "绩效C级需要制定改进计划",
        "expected_topic": "绩效"
    },
]


# ── LLM 语义评测函数（核心改进）────────────────────────────
def llm_judge(question: str, expected: str, actual: str) -> dict:
    """
    用 LLM 判断答案语义是否正确
    返回：{"correct": True/False, "reason": "..."}
    """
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
    except:
        return {"correct": False, "reason": "解析失败"}


# ── 被测函数：带反思的 RAG 问答 ───────────────────────────
def ask_with_reflection(question: str) -> dict:
    start = time.time()
    search_query = question
    retry_count = 0
    retrieved_topic = "无"
    answer = ""

    for _ in range(3):
        results = kb_collection.query(query_texts=[search_query], n_results=2)
        retrieved_topic = results["metadatas"][0][0]["topic"] if results["ids"][0] else "无"
        docs = "\n\n".join([
            f"【{results['metadatas'][0][i]['topic']}】\n{results['documents'][0][i]}"
            for i in range(len(results["ids"][0]))
        ]) if results["ids"][0] else "未找到"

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
                    "content": '评估回答质量，返回JSON：{"quality":"good/bad","new_query":"..."}'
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
        except:
            break

    return {
        "answer": answer,
        "retrieved_topic": retrieved_topic,
        "retry_count": retry_count,
        "latency_ms": round((time.time() - start) * 1000)
    }


# ── 评测单条 ─────────────────────────────────────────────
def evaluate_one(item: dict) -> dict:
    print(f"  评测 {item['id']}: {item['question'][:25]}...")

    result = ask_with_reflection(item["question"])

    # LLM 语义判断
    judge = llm_judge(
        item["question"],
        item["expected_answer"],
        result["answer"]
    )

    retrieval_correct = result["retrieved_topic"] == item["expected_topic"]

    print(f"    答案{'✅' if judge['correct'] else '❌'} "
          f"检索{'✅' if retrieval_correct else '❌'} "
          f"重试{result['retry_count']}次 "
          f"{result['latency_ms']}ms | {judge['reason'][:30]}")

    return {
        "id": item["id"],
        "question": item["question"],
        "expected_answer": item["expected_answer"],
        "actual_answer": result["answer"][:150],
        "answer_correct": judge["correct"],
        "judge_reason": judge["reason"],
        "retrieval_correct": retrieval_correct,
        "retry_count": result["retry_count"],
        "latency_ms": result["latency_ms"],
        "expected_topic": item["expected_topic"],
        "retrieved_topic": result["retrieved_topic"],
    }


# ── 生成报告 ─────────────────────────────────────────────
def generate_report(results: list[dict]) -> dict:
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
    print("\n" + "=" * 50)
    print("📊 评测报告（LLM 语义评测）")
    print("=" * 50)
    print(f"评测时间:     {report['timestamp'][:19]}")
    print(f"评测方式:     {report['eval_method']}")
    print(f"评测题数:     {report['total_questions']} 题")
    print()
    print(f"答案准确率:   {m['answer_accuracy']}")
    print(f"检索准确率:   {m['retrieval_accuracy']}")
    print(f"反思触发率:   {m['retry_rate']}")
    print()
    print(f"平均响应延迟: {m['avg_latency_ms']} ms")
    print(f"最快响应:     {m['min_latency_ms']} ms")
    print(f"最慢响应:     {m['max_latency_ms']} ms")
    print("=" * 50)

    failed = [r for r in report["details"] if not r["answer_correct"]]
    if failed:
        print(f"\n❌ 答案有误的题（{len(failed)}题）:")
        for r in failed:
            print(f"  [{r['id']}] {r['question']}")
            print(f"       标准答案: {r['expected_answer']}")
            print(f"       实际答案: {r['actual_answer'][:60]}...")
            print(f"       原因: {r['judge_reason']}")
    else:
        print("\n✅ 所有题目答案正确！")


# ── 主程序 ────────────────────────────────────────────────
if __name__ == "__main__":
    if not kb_collection:
        print("❌ 知识库未初始化，请先运行 rebuild_kb.py")
        sys.exit(1)

    print(f"开始评测，共 {len(EVAL_DATASET)} 题（LLM 语义评测）...")
    print("-" * 50)

    results = [evaluate_one(item) for item in EVAL_DATASET]
    report  = generate_report(results)
    print_report(report)

    path = f"eval_report_{datetime.datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
    with open(path, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    print(f"\n报告已保存: {path}")
