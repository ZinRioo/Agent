"""
Demo 12: SFT 数据集构造
目标：理解监督微调（SFT）的数据格式，并用 LLM 生成合成训练数据

核心知识点：
  1. SFT 数据格式：Alpaca 格式 vs ShareGPT（对话）格式
  2. 数据质量 > 数据数量（100 条精标 >> 10000 条噪声）
  3. 用强 LLM 生成合成数据（Self-Instruct / Evol-Instruct）
  4. 数据去重与质量过滤

SFT 训练数据格式对比：
  Alpaca 格式（单轮指令）：
    {"instruction": "...", "input": "...", "output": "..."}

  ShareGPT / 对话格式（多轮）：
    {"conversations": [
        {"role": "system", "content": "..."},
        {"role": "user",   "content": "..."},
        {"role": "assistant", "content": "..."}
    ]}
"""
import os
import json
import random
import hashlib
from openai import OpenAI

llm = OpenAI(
    api_key=os.environ.get("DEEPSEEK_API_KEY"),
    base_url="https://api.deepseek.com"
)

# ── 种子任务（Seed Tasks）────────────────────────────────
# Self-Instruct 方法：先写少量种子，让 LLM 扩展出更多
SEED_TASKS = [
    "解释什么是梯度下降",
    "用 Python 写一个冒泡排序",
    "把下面的英文翻译成中文",
    "总结这篇文章的主要观点",
    "写一封请假邮件",
]


# ── Step 1: Alpaca 格式数据生成 ────────────────────────────
def generate_alpaca_sample(topic: str) -> dict:
    """
    给定主题，让 LLM 生成一条 Alpaca 格式训练数据
    Alpaca 格式适合：单轮问答、分类、翻译等任务
    """
    resp = llm.chat.completions.create(
        model="deepseek-chat",
        messages=[
            {
                "role": "system",
                "content": (
                    "你是训练数据生成专家。根据给定主题，生成一条高质量的指令微调数据。\n"
                    "只返回 JSON，格式：\n"
                    '{"instruction": "清晰的指令", "input": "可选的输入内容，无则为空字符串", '
                    '"output": "高质量的回复"}'
                )
            },
            {"role": "user", "content": f"主题：{topic}"}
        ],
        temperature=0.8,  # 适当提高多样性
    )
    try:
        return json.loads(resp.choices[0].message.content)
    except json.JSONDecodeError:
        return None


# ── Step 2: ShareGPT 多轮对话格式生成 ─────────────────────
def generate_sharegpt_sample(scenario: str) -> dict:
    """
    生成多轮对话格式数据
    ShareGPT 格式适合：客服、助手类、需要上下文的任务
    """
    resp = llm.chat.completions.create(
        model="deepseek-chat",
        messages=[
            {
                "role": "system",
                "content": (
                    "生成一段真实的多轮对话训练数据（2-3轮）。\n"
                    "只返回 JSON，格式：\n"
                    '{"conversations": ['
                    '{"role": "system", "content": "系统提示"},'
                    '{"role": "user", "content": "第一轮问题"},'
                    '{"role": "assistant", "content": "第一轮回答"},'
                    '{"role": "user", "content": "追问"},'
                    '{"role": "assistant", "content": "第二轮回答"}'
                    "]}"
                )
            },
            {"role": "user", "content": f"对话场景：{scenario}"}
        ],
        temperature=0.9,
    )
    try:
        return json.loads(resp.choices[0].message.content)
    except json.JSONDecodeError:
        return None


# ── Step 3: Evol-Instruct 数据增强（指令进化）─────────────
def evolve_instruction(instruction: str, strategy: str = "complexity") -> str:
    """
    WizardLM 的核心方法：让 LLM 将简单指令进化为更复杂的版本
    strategy:
      - complexity: 增加约束条件，使指令更难
      - diversity:  从不同角度改写同一个问题
    """
    prompts = {
        "complexity": (
            f"将以下指令改写得更复杂，增加具体约束条件，使模型更难回答，但保持合理性：\n"
            f"原始指令：{instruction}\n"
            f"只返回改写后的指令，不需要解释。"
        ),
        "diversity": (
            f"从不同角度改写以下指令，保持语义相近但表达方式完全不同：\n"
            f"原始指令：{instruction}\n"
            f"只返回改写后的指令，不需要解释。"
        ),
    }
    resp = llm.chat.completions.create(
        model="deepseek-chat",
        messages=[{"role": "user", "content": prompts[strategy]}],
        temperature=0.7,
    )
    return resp.choices[0].message.content.strip()


# ── Step 4: 数据质量过滤 ──────────────────────────────────
def quality_filter(samples: list[dict]) -> list[dict]:
    """
    简单的质量过滤规则（生产中通常更复杂）：
      1. 去重（基于 instruction 的哈希）
      2. 长度过滤（太短的输出通常质量差）
      3. 拒绝回复过滤（"我无法...", "作为AI..."）
    """
    seen_hashes = set()
    filtered = []
    reject_keywords = ["我无法", "作为AI", "我不能", "I cannot", "As an AI"]

    for s in samples:
        if s is None:
            continue

        # 兼容两种格式
        if "instruction" in s:
            text = s.get("instruction", "") + s.get("output", "")
            output = s.get("output", "")
        elif "conversations" in s:
            convs = s.get("conversations", [])
            text = " ".join(c["content"] for c in convs)
            # 取最后一个 assistant 回复作为质量检查目标
            output = next(
                (c["content"] for c in reversed(convs) if c["role"] == "assistant"),
                ""
            )
        else:
            continue

        # 去重
        h = hashlib.md5(text[:200].encode()).hexdigest()
        if h in seen_hashes:
            continue
        seen_hashes.add(h)

        # 长度过滤
        if len(output) < 20:
            continue

        # 拒绝回复过滤
        if any(kw in output for kw in reject_keywords):
            continue

        filtered.append(s)

    return filtered


# ── Step 5: 转换为 HuggingFace 训练格式 ───────────────────
def to_chat_format(sample: dict) -> dict:
    """
    将数据统一转换为 HuggingFace ChatML 格式
    这是 SFTTrainer 最常用的输入格式
    """
    if "conversations" in sample:
        return {"messages": [
            {"role": c["role"], "content": c["content"]}
            for c in sample["conversations"]
        ]}
    else:
        messages = []
        if sample.get("input"):
            user_content = f"{sample['instruction']}\n\n{sample['input']}"
        else:
            user_content = sample["instruction"]

        messages.append({"role": "user", "content": user_content})
        messages.append({"role": "assistant", "content": sample["output"]})
        return {"messages": messages}


# ── 主流程 ────────────────────────────────────────────────
if __name__ == "__main__":
    print("=" * 55)
    print("Step 1: 生成 Alpaca 格式数据（单轮指令）")
    print("=" * 55)

    alpaca_samples = []
    scenarios = [
        "Python 数据结构", "机器学习概念", "写作技巧", "数学计算", "代码调试"
    ]
    for topic in scenarios:
        sample = generate_alpaca_sample(topic)
        if sample:
            alpaca_samples.append(sample)
            print(f"  ✅ [{topic}] instruction: {sample['instruction'][:40]}...")

    print(f"\n共生成 {len(alpaca_samples)} 条 Alpaca 数据")

    print("\n" + "=" * 55)
    print("Step 2: 生成 ShareGPT 格式数据（多轮对话）")
    print("=" * 55)

    sharegpt_samples = []
    dialog_scenarios = [
        "用户询问如何优化 Python 代码性能",
        "用户学习 Transformer 注意力机制",
    ]
    for scene in dialog_scenarios:
        sample = generate_sharegpt_sample(scene)
        if sample:
            sharegpt_samples.append(sample)
            turns = len([c for c in sample["conversations"] if c["role"] == "user"])
            print(f"  ✅ {turns} 轮对话 | {scene[:30]}...")

    print(f"\n共生成 {len(sharegpt_samples)} 条 ShareGPT 数据")

    print("\n" + "=" * 55)
    print("Step 3: Evol-Instruct 指令进化")
    print("=" * 55)

    original = "写一个 Python 函数计算列表平均值"
    print(f"原始指令: {original}")

    evolved_complex = evolve_instruction(original, "complexity")
    print(f"\n[复杂化] {evolved_complex}")

    evolved_diverse = evolve_instruction(original, "diversity")
    print(f"\n[多样化] {evolved_diverse}")

    print("\n" + "=" * 55)
    print("Step 4: 数据质量过滤")
    print("=" * 55)

    all_samples = alpaca_samples + sharegpt_samples
    # 模拟加入一些低质量数据测试过滤效果
    all_samples.append({"instruction": "测试", "input": "", "output": "我无法回答"})
    all_samples.append({"instruction": "测试", "input": "", "output": "短"})
    all_samples.append(None)

    before = len(all_samples)
    filtered = quality_filter(all_samples)
    after = len(filtered)
    print(f"过滤前: {before} 条 → 过滤后: {after} 条（移除 {before - after} 条低质量数据）")

    print("\n" + "=" * 55)
    print("Step 5: 转换为 HuggingFace ChatML 训练格式")
    print("=" * 55)

    chat_formatted = [to_chat_format(s) for s in filtered]
    print(f"转换完成，共 {len(chat_formatted)} 条")
    print("\n示例（第1条）:")
    print(json.dumps(chat_formatted[0], ensure_ascii=False, indent=2))

    # 保存数据集
    output_path = "sft_dataset.jsonl"
    with open(output_path, "w", encoding="utf-8") as f:
        for item in chat_formatted:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")
    print(f"\n✅ 数据集已保存: {output_path}（{len(chat_formatted)} 条）")

    print("\n" + "=" * 55)
    print("💡 数据构建核心原则")
    print("=" * 55)
    print("  1. 质量 > 数量：1000 条精标 >> 100000 条噪声数据")
    print("  2. 多样性：覆盖目标任务的所有子类型")
    print("  3. 难度分布：简单/中等/困难 = 4:4:2")
    print("  4. 合成数据需人工抽样验证（≥5% 抽检）")
    print("  5. 避免数据泄露：测试集必须与训练集完全隔离")
