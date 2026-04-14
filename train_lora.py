"""
LoRA SFT 训练脚本
GPU: RTX 4070 Laptop 8GB
模型: Qwen/Qwen2.5-0.5B-Instruct

运行：python train_lora.py
"""
import os
import json
import torch
from datasets import Dataset
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import LoraConfig, get_peft_model, TaskType
from trl import SFTTrainer, SFTConfig

# ── 配置区（按需修改）────────────────────────────────────────
MODEL_NAME    = "Qwen/Qwen2.5-0.5B-Instruct"
OUTPUT_DIR    = "./outputs/lora-sft"
DATA_PATH     = "sft_dataset.jsonl"   # 有则加载，无则用内置数据
MAX_SEQ_LEN   = 512
EPOCHS        = 3
BATCH_SIZE    = 2
GRAD_ACCUM    = 8                      # 等效 batch = 2×8 = 16
LR            = 2e-4
LORA_RANK     = 8
LORA_ALPHA    = 16

# ── 内置训练数据（无 sft_dataset.jsonl 时使用）───────────────
BUILTIN_DATA = [
    {"messages": [
        {"role": "user", "content": "解释什么是机器学习？"},
        {"role": "assistant", "content": "机器学习是人工智能的一个分支，让计算机从数据中自动学习规律，而不需要显式编程。它分为监督学习（有标签数据）、无监督学习（无标签数据）和强化学习（通过奖励信号学习）三大类。"},
    ]},
    {"messages": [
        {"role": "user", "content": "Python 中列表和元组的区别是什么？"},
        {"role": "assistant", "content": "主要区别有两点：\n1. **可变性**：列表（list）可以修改、增删元素；元组（tuple）创建后不可修改。\n2. **性能**：元组比列表略快，内存占用更少。\n\n使用建议：数据不需要修改时用元组（如坐标、配置），需要动态增删时用列表。"},
    ]},
    {"messages": [
        {"role": "user", "content": "什么是过拟合？如何防止？"},
        {"role": "assistant", "content": "过拟合是指模型在训练集上表现很好，但在测试集上表现差，原因是模型记住了训练数据的噪声而非真正的规律。\n\n防止方法：\n1. 增加训练数据\n2. 使用 Dropout\n3. L1/L2 正则化\n4. 早停（Early Stopping）\n5. 数据增强"},
    ]},
    {"messages": [
        {"role": "user", "content": "用 Python 写一个计算斐波那契数列的函数"},
        {"role": "assistant", "content": "```python\ndef fibonacci(n: int) -> list[int]:\n    \"\"\"返回前 n 个斐波那契数\"\"\"\n    if n <= 0:\n        return []\n    if n == 1:\n        return [0]\n    \n    fib = [0, 1]\n    for _ in range(2, n):\n        fib.append(fib[-1] + fib[-2])\n    return fib\n\n# 示例\nprint(fibonacci(10))  # [0, 1, 1, 2, 3, 5, 8, 13, 21, 34]\n```"},
    ]},
    {"messages": [
        {"role": "user", "content": "什么是梯度下降？"},
        {"role": "assistant", "content": "梯度下降是训练神经网络的核心优化算法。\n\n**原理**：沿着损失函数梯度的反方向更新参数，每次走一小步（学习率），逐步找到损失最小的点。\n\n**公式**：θ = θ - α·∇L(θ)\n- θ：模型参数\n- α：学习率\n- ∇L：损失函数的梯度\n\n**变体**：\n- SGD：每次用单个样本计算梯度，快但不稳定\n- Mini-batch GD：每次用一小批样本，平衡速度和稳定性\n- Adam：自适应学习率，目前最常用"},
    ]},
    {"messages": [
        {"role": "user", "content": "Transformer 的自注意力机制是什么？"},
        {"role": "assistant", "content": "自注意力（Self-Attention）让序列中每个位置都能「关注」序列中所有其他位置。\n\n**三个矩阵**：\n- Q（Query）：当前位置在「问什么」\n- K（Key）：每个位置「有什么」\n- V（Value）：实际要提取的信息\n\n**计算步骤**：\n1. 相似度：score = Q·Kᵀ / √d_k\n2. 归一化：权重 = softmax(score)\n3. 加权求和：输出 = 权重 × V\n\n**好处**：不像 RNN 需要逐步处理，可以并行计算，且能捕获长距离依赖。"},
    ]},
    {"messages": [
        {"role": "user", "content": "如何评估一个分类模型的好坏？"},
        {"role": "assistant", "content": "常用评估指标：\n\n1. **准确率（Accuracy）**：预测正确的比例。类别不平衡时会产生误导。\n\n2. **精确率（Precision）**：预测为正的样本中真正为正的比例。关注「误报」。\n\n3. **召回率（Recall）**：真正为正的样本中被正确预测的比例。关注「漏报」。\n\n4. **F1 Score**：精确率和召回率的调和平均，综合评估。\n\n5. **AUC-ROC**：不同阈值下模型区分正负样本的能力，越接近 1 越好。\n\n**选择建议**：医疗诊断看召回率（不能漏诊），垃圾邮件过滤看精确率（不能误判正常邮件）。"},
    ]},
    {"messages": [
        {"role": "user", "content": "什么是 Batch Normalization？"},
        {"role": "assistant", "content": "Batch Normalization（批归一化）是一种让神经网络训练更稳定、更快的技术。\n\n**做什么**：在每一层的输出上，把数据归一化为均值为 0、方差为 1，然后再用可学习的参数 γ 和 β 缩放平移。\n\n**好处**：\n1. 缓解梯度消失/爆炸\n2. 允许使用更大的学习率\n3. 有一定正则化效果（可减少 Dropout 的使用）\n\n**注意**：训练时用 batch 的统计量，推理时用训练过程中累积的移动平均值。"},
    ]},
]


# ── 加载数据 ──────────────────────────────────────────────
def load_data():
    if os.path.exists(DATA_PATH):
        data = []
        with open(DATA_PATH, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    data.append(json.loads(line))
        print(f"✅ 从 {DATA_PATH} 加载 {len(data)} 条数据")
    else:
        data = BUILTIN_DATA
        print(f"⚠️  未找到 {DATA_PATH}，使用内置 {len(data)} 条数据")
        print("   （可先运行 python demo/12_sft_data_prep.py 生成更多数据）")
    return data


# ── 主训练流程 ────────────────────────────────────────────
def main():
    print("=" * 55)
    print("LoRA SFT 训练")
    print(f"模型: {MODEL_NAME}")
    print(f"GPU:  {torch.cuda.get_device_name(0)}")
    print(f"显存: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.1f} GB")
    print("=" * 55)

    # 1. 加载数据
    data = load_data()
    dataset = Dataset.from_list(data)

    # 划分训练集/验证集（9:1）
    split = dataset.train_test_split(test_size=0.1, seed=42)
    train_dataset = split["train"]
    eval_dataset  = split["test"]
    print(f"\n训练集: {len(train_dataset)} 条 | 验证集: {len(eval_dataset)} 条")

    # 2. 加载 Tokenizer
    print(f"\n加载 Tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, trust_remote_code=True)
    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    # 3. 加载模型（FP16）
    print(f"加载模型（FP16）...")
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME,
        dtype=torch.float16,
        device_map="auto",
        trust_remote_code=True,
    )
    model.config.use_cache = False   # 训练时关闭 KV cache

    # 4. 配置 LoRA
    print(f"配置 LoRA（rank={LORA_RANK}）...")
    lora_config = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=LORA_RANK,
        lora_alpha=LORA_ALPHA,
        lora_dropout=0.05,
        target_modules=[
            "q_proj", "k_proj", "v_proj", "o_proj",
            "gate_proj", "up_proj", "down_proj",
        ],
        bias="none",
    )
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()

    # 5. 训练配置
    tokenizer.model_max_length = MAX_SEQ_LEN   # TRL 1.0 在 tokenizer 上设置长度

    sft_config = SFTConfig(
        output_dir=OUTPUT_DIR,
        num_train_epochs=EPOCHS,
        per_device_train_batch_size=BATCH_SIZE,
        per_device_eval_batch_size=BATCH_SIZE,
        gradient_accumulation_steps=GRAD_ACCUM,
        learning_rate=LR,
        lr_scheduler_type="cosine",
        warmup_ratio=0.05,
        fp16=True,
        logging_steps=5,
        eval_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        report_to="none",
        dataloader_pin_memory=False,
    )

    # 6. 启动训练
    print(f"\n开始训练...")
    trainer = SFTTrainer(
        model=model,
        args=sft_config,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        processing_class=tokenizer,
    )

    trainer.train()

    # 7. 保存 LoRA adapter
    print(f"\n保存 LoRA adapter...")
    adapter_path = os.path.join(OUTPUT_DIR, "adapter")
    model.save_pretrained(adapter_path)
    tokenizer.save_pretrained(adapter_path)
    print(f"✅ 已保存到 {adapter_path}")

    # 8. 快速推理测试
    print("\n" + "=" * 55)
    print("推理测试")
    print("=" * 55)
    model.eval()
    test_questions = [
        "什么是梯度下降？",
        "Python 列表和元组的区别？",
    ]
    for q in test_questions:
        messages = [{"role": "user", "content": q}]
        text = tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        inputs = tokenizer(text, return_tensors="pt").to(model.device)
        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_new_tokens=200,
                temperature=0.7,
                do_sample=True,
                pad_token_id=tokenizer.eos_token_id,
            )
        response = tokenizer.decode(
            outputs[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True
        )
        print(f"\nQ: {q}")
        print(f"A: {response}")

    print("\n✅ 训练完成！")


if __name__ == "__main__":
    main()
