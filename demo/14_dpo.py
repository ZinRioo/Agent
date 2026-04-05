"""
Demo 14: DPO 偏好对齐（后训练）
目标：理解 RLHF 与 DPO 的关系，用 DPO 让模型更符合人类偏好

核心知识点：
  1. 为什么需要对齐：SFT 之后模型"能做"，对齐让模型"愿意做对的事"
  2. RLHF 流程：SFT → 奖励模型训练 → PPO 强化学习（复杂，不稳定）
  3. DPO 原理：绕过奖励模型，直接从偏好数据优化策略（简单，稳定）
  4. SimPO / ORPO：DPO 的简化变体，无需参考模型

后训练技术路线图：
  ┌─────────────────────────────────────────────────┐
  │  预训练（Pre-training）                          │
  │  → 学会语言，但不会听话                          │
  ├─────────────────────────────────────────────────┤
  │  SFT（Supervised Fine-Tuning）  ← Demo 13       │
  │  → 学会按格式回答，但不一定回答得好              │
  ├─────────────────────────────────────────────────┤
  │  偏好对齐（DPO / RLHF）        ← 本 Demo        │
  │  → 学会区分"好回答"和"坏回答"，持续优化         │
  └─────────────────────────────────────────────────┘

依赖安装：pip install transformers trl peft accelerate datasets openai
"""
import os
import json
import random
from openai import OpenAI

llm = OpenAI(
    api_key=os.environ.get("DEEPSEEK_API_KEY"),
    base_url="https://api.deepseek.com"
)

# ── Step 1: RLHF vs DPO 原理对比 ──────────────────────────
def explain_rlhf_vs_dpo():
    print("=" * 60)
    print("RLHF vs DPO 原理对比")
    print("=" * 60)
    print("""
  RLHF（Reinforcement Learning from Human Feedback）：
  ┌──────────────────────────────────────────────────────┐
  │ 1. 收集偏好数据 (chosen, rejected)                    │
  │ 2. 训练奖励模型 RM（学习"什么是好回答"）              │
  │ 3. 用 PPO 算法，让 LLM 最大化 RM 分数                 │
  │                                                        │
  │ 问题：三个模型（SFT+RM+策略），训练不稳定，超参多     │
  └──────────────────────────────────────────────────────┘

  DPO（Direct Preference Optimization，Rafailov 2023）：
  ┌──────────────────────────────────────────────────────┐
  │ 1. 收集偏好数据 (chosen, rejected)                    │
  │ 2. 直接优化：增加 chosen 的对数概率，                  │
  │              降低 rejected 的对数概率                  │
  │                                                        │
  │ 数学上等价于 RLHF，但无需显式训练奖励模型             │
  │ 优点：只需两个模型（参考模型 + 训练模型），稳定        │
  └──────────────────────────────────────────────────────┘

  DPO 损失函数（直觉理解）：
    L_DPO = -log σ( β·log[π(chosen)/π_ref(chosen)]
                   -β·log[π(rejected)/π_ref(rejected)] )

    β = 温度系数，控制偏离参考模型的幅度（通常 0.1~0.5）
    越大 = 越保守（不敢偏离 SFT 模型）
    越小 = 越激进（容易忘记 SFT 能力）
    """)


# ── Step 2: 偏好数据格式 ──────────────────────────────────
def explain_preference_data():
    print("=" * 60)
    print("DPO 偏好数据格式")
    print("=" * 60)

    example = {
        "prompt": "如何提高代码可读性？",
        "chosen": (
            "提高代码可读性有几个关键方法：\n"
            "1. **命名清晰**：变量和函数名要能表达意图，如 `calculate_tax()` 而非 `func1()`\n"
            "2. **单一职责**：每个函数只做一件事，长度控制在 20-30 行内\n"
            "3. **注释策略**：注释解释「为什么」而非「是什么」\n"
            "4. **统一风格**：使用 linter（如 flake8/black）保持一致性\n"
            "总结：好的代码应该像优秀的散文，读来流畅自然。"
        ),
        "rejected": (
            "可以用好的变量名，还有注释，代码要整洁，"
            "函数不要太长，总之就是要写得好一点，这样别人看起来容易懂。"
        )
    }

    print("\n数据结构：")
    print(json.dumps(example, ensure_ascii=False, indent=2))
    print()
    print("关键原则：")
    print("  chosen  = 你希望模型学习的回答风格")
    print("  rejected = 你不希望模型输出的回答")
    print()
    print("chosen 应该比 rejected：")
    print("  ✅ 更有结构（列表、标题）")
    print("  ✅ 更有深度（有例子、有解释）")
    print("  ✅ 更安全（无有害内容）")
    print("  ✅ 更诚实（不编造信息）")
    return example


# ── Step 3: 用 LLM 自动生成偏好数据 ──────────────────────
def generate_preference_pair(question: str) -> dict:
    """
    用 LLM 自动生成 (chosen, rejected) 对
    实际项目中通常结合人工标注
    """
    # 生成高质量回答
    chosen_resp = llm.chat.completions.create(
        model="deepseek-chat",
        messages=[
            {
                "role": "system",
                "content": (
                    "你是专业的 AI 助手。请给出结构清晰、有深度、有具体例子的高质量回答。"
                    "使用 Markdown 格式，分点说明，包含总结。"
                )
            },
            {"role": "user", "content": question}
        ],
        temperature=0.3,
    )

    # 生成低质量回答（模拟 rejected）
    rejected_resp = llm.chat.completions.create(
        model="deepseek-chat",
        messages=[
            {
                "role": "system",
                "content": (
                    "你是一个初级助手，请给出简短、模糊、缺乏细节的回答。"
                    "不要使用 Markdown，直接写一两句话即可。"
                )
            },
            {"role": "user", "content": question}
        ],
        temperature=0.9,
    )

    return {
        "prompt": question,
        "chosen": chosen_resp.choices[0].message.content,
        "rejected": rejected_resp.choices[0].message.content,
    }


# ── Step 4: 偏好数据质量检验 ──────────────────────────────
def verify_preference_quality(pair: dict) -> dict:
    """
    用 LLM 充当裁判，验证 chosen 确实优于 rejected
    防止标注噪声（chosen 和 rejected 标反的情况）
    """
    resp = llm.chat.completions.create(
        model="deepseek-chat",
        messages=[
            {
                "role": "system",
                "content": (
                    "你是客观的质量评估员。比较两个回答，判断哪个更好。\n"
                    "只返回 JSON：{\"winner\": \"A\" 或 \"B\", "
                    "\"reason\": \"简短理由\", "
                    "\"quality_gap\": \"large/medium/small\"}"
                )
            },
            {
                "role": "user",
                "content": (
                    f"问题：{pair['prompt']}\n\n"
                    f"回答 A：{pair['chosen'][:300]}\n\n"
                    f"回答 B：{pair['rejected'][:300]}"
                )
            }
        ]
    )
    try:
        result = json.loads(resp.choices[0].message.content)
        result["valid"] = (result.get("winner") == "A")  # A = chosen
        return result
    except:
        return {"valid": False, "reason": "解析失败"}


# ── Step 5: DPO 训练代码（需要 GPU）──────────────────────
DPO_TRAINING_CODE = '''
"""
DPO 训练示例（需要 GPU + 依赖包）
前提：已完成 SFT（Demo 13），outputs/merged-model 是 SFT 后的模型
"""
import torch
from datasets import Dataset
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import LoraConfig
from trl import DPOTrainer, DPOConfig

SFT_MODEL = "./outputs/merged-model"   # SFT 后的模型路径

# ── 1. 加载 SFT 模型作为初始策略 ──────────────────────────
tokenizer = AutoTokenizer.from_pretrained(SFT_MODEL)
tokenizer.pad_token = tokenizer.eos_token

model = AutoModelForCausalLM.from_pretrained(
    SFT_MODEL,
    torch_dtype=torch.float16,
    device_map="auto",
)

# DPO 需要参考模型（reference model = SFT 模型的冻结副本）
# TRL 会自动创建参考模型，无需手动加载

# ── 2. 加载偏好数据集 ──────────────────────────────────────
import json
data = []
with open("dpo_dataset.jsonl") as f:
    for line in f:
        data.append(json.loads(line))

dataset = Dataset.from_list(data)
# 数据集必须包含三个字段：prompt, chosen, rejected

# ── 3. LoRA 配置（DPO 也推荐用 LoRA，节省显存）──────────────
lora_config = LoraConfig(
    r=16,
    lora_alpha=32,
    target_modules=["q_proj", "v_proj", "k_proj", "o_proj"],
    lora_dropout=0.05,
    bias="none",
    task_type="CAUSAL_LM",
)

# ── 4. DPO 训练配置 ───────────────────────────────────────
dpo_config = DPOConfig(
    output_dir="./outputs/dpo",
    num_train_epochs=1,             # DPO 通常只需 1-2 epoch
    per_device_train_batch_size=1,
    gradient_accumulation_steps=16,
    learning_rate=5e-7,             # DPO 学习率比 SFT 小很多
    beta=0.1,                       # 偏离参考模型的惩罚系数
    lr_scheduler_type="cosine",
    warmup_ratio=0.1,
    fp16=True,
    logging_steps=10,
    save_strategy="epoch",
    max_length=1024,
    max_prompt_length=512,
    report_to="none",
)

# ── 5. 启动 DPO 训练 ──────────────────────────────────────
trainer = DPOTrainer(
    model=model,
    ref_model=None,      # None = 自动创建参考模型（SFT 模型的冻结副本）
    args=dpo_config,
    train_dataset=dataset,
    tokenizer=tokenizer,
    peft_config=lora_config,
)

trainer.train()

# ── 6. 保存对齐后的模型 ────────────────────────────────────
trainer.save_model("./outputs/dpo-adapter")
print("✅ DPO 对齐完成，模型已保存")
'''

# ── Step 6: 新兴后训练方法对比 ────────────────────────────
def compare_alignment_methods():
    print("\n" + "=" * 60)
    print("后训练对齐方法对比（2024-2025）")
    print("=" * 60)
    methods = [
        {
            "name": "RLHF + PPO",
            "paper": "InstructGPT (OpenAI, 2022)",
            "pros": "效果最好，可持续改进",
            "cons": "需要奖励模型，训练复杂不稳定",
            "use_when": "有大量标注预算和工程资源",
        },
        {
            "name": "DPO",
            "paper": "Rafailov et al., 2023",
            "pros": "简单稳定，无需奖励模型",
            "cons": "需要参考模型，内存占用大",
            "use_when": "中等规模项目，推荐默认选择",
        },
        {
            "name": "SimPO",
            "paper": "Meng et al., 2024",
            "pros": "无需参考模型，内存更少",
            "cons": "需要调 γ（奖励 margin）超参",
            "use_when": "显存紧张时替代 DPO",
        },
        {
            "name": "ORPO",
            "paper": "Hong et al., 2024",
            "pros": "SFT + 对齐一步完成，训练效率高",
            "cons": "SFT 和对齐可能互相干扰",
            "use_when": "想用一步训练完成 SFT+对齐",
        },
        {
            "name": "GRPO",
            "paper": "DeepSeek-R1 (2025)",
            "pros": "适合推理任务，生成多样性强",
            "cons": "需要可验证的奖励信号（如数学题）",
            "use_when": "训练推理/数学/代码生成模型",
        },
    ]

    for m in methods:
        print(f"\n  【{m['name']}】({m['paper']})")
        print(f"    ✅ 优点: {m['pros']}")
        print(f"    ❌ 缺点: {m['cons']}")
        print(f"    📌 适用: {m['use_when']}")


# ── 主程序 ────────────────────────────────────────────────
if __name__ == "__main__":
    explain_rlhf_vs_dpo()
    example = explain_preference_data()

    print("\n" + "=" * 60)
    print("Step 3: 用 LLM 自动生成偏好数据")
    print("=" * 60)

    questions = [
        "如何学好机器学习？",
        "Python 和 Java 哪个更好？",
    ]

    preference_pairs = []
    for q in questions:
        print(f"\n  生成: {q}")
        pair = generate_preference_pair(q)
        preference_pairs.append(pair)

        print(f"  chosen  ({len(pair['chosen'])} chars): {pair['chosen'][:80]}...")
        print(f"  rejected ({len(pair['rejected'])} chars): {pair['rejected'][:80]}...")

    print("\n" + "=" * 60)
    print("Step 4: 偏好数据质量验证")
    print("=" * 60)

    valid_pairs = []
    for pair in preference_pairs:
        result = verify_preference_quality(pair)
        status = "✅ 有效" if result.get("valid") else "❌ 无效（标注可能有误）"
        print(f"  {status} | 质量差距: {result.get('quality_gap', '?')} | {result.get('reason', '')[:50]}")
        if result.get("valid"):
            valid_pairs.append(pair)

    # 保存偏好数据集
    output_path = "dpo_dataset.jsonl"
    with open(output_path, "w", encoding="utf-8") as f:
        for pair in valid_pairs:
            f.write(json.dumps(pair, ensure_ascii=False) + "\n")
    print(f"\n✅ 保存 {len(valid_pairs)} 条有效偏好数据到 {output_path}")

    compare_alignment_methods()

    print("\n" + "=" * 60)
    print("完整 DPO 训练流程")
    print("=" * 60)
    print("  1. python demo/12_sft_data_prep.py   # 生成 SFT 数据")
    print("  2. python demo/13_sft_lora.py        # SFT 微调（需 GPU）")
    print("  3. python demo/14_dpo.py             # 生成偏好数据")
    print("  4. 用 DPO_TRAINING_CODE 启动 DPO 训练（需 GPU）")
    print()
    print("  查看 DPO 训练代码：")
    print("  python -c \"import demo.14_dpo as m; print(m.DPO_TRAINING_CODE)\"")
