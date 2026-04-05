"""
Demo 13: LoRA 微调（SFT 训练）
目标：用 LoRA 对小模型进行监督微调，理解后训练全流程

核心知识点：
  1. 为什么用 LoRA：全量微调 7B 模型需要 ~56GB 显存，LoRA 只需 ~8GB
  2. LoRA 原理：W = W0 + ΔW，其中 ΔW = A·B（低秩分解）
  3. QLoRA：在 LoRA 基础上对基座模型做 4-bit 量化，进一步降低显存
  4. SFTTrainer：HuggingFace TRL 库的标准微调训练器
  5. 训练后：合并 LoRA 权重 / 推送到 HuggingFace Hub

显存需求估算（以 Qwen2.5-0.5B 为例）：
  全量 FP16:  ~1GB（0.5B 参数 × 2 bytes）
  LoRA FP16:  ~0.8GB（只训练 adapter 层）
  QLoRA 4bit: ~0.4GB（基座量化 + adapter FP16）

依赖安装（运行前执行）：
  pip install transformers trl peft accelerate bitsandbytes datasets
"""

# ── 依赖导入（懒加载，避免未安装时直接报错）─────────────────
def check_dependencies():
    missing = []
    for pkg in ["transformers", "trl", "peft", "accelerate", "datasets"]:
        try:
            __import__(pkg)
        except ImportError:
            missing.append(pkg)
    if missing:
        print(f"❌ 缺少依赖：{', '.join(missing)}")
        print(f"   运行：pip install {' '.join(missing)}")
        return False
    return True


# ── LoRA 原理演示（纯 Python，无需 GPU）──────────────────
import numpy as np

def lora_concept_demo():
    """
    用矩阵运算演示 LoRA 的核心思想
    不需要 GPU，任何机器都能运行
    """
    print("=" * 55)
    print("LoRA 核心原理演示")
    print("=" * 55)

    d_model, d_out = 768, 768   # 假设的权重矩阵维度
    rank = 8                     # LoRA 秩（远小于 d_model）

    # 预训练权重（冻结，不更新）
    W0 = np.random.randn(d_model, d_out) * 0.02

    # LoRA 分解：ΔW = A · B
    # A: (d_model, rank)，B: (rank, d_out)
    A = np.random.randn(d_model, rank) * 0.02   # 随机初始化
    B = np.zeros((rank, d_out))                 # 初始化为 0（保证 ΔW=0 开始训练）

    delta_W = A @ B   # 低秩矩阵

    print(f"原始权重矩阵 W0:       {W0.shape}  → {W0.size:,} 个参数")
    print(f"LoRA 矩阵 A:           {A.shape}   → {A.size:,} 个参数")
    print(f"LoRA 矩阵 B:           {B.shape}   → {B.size:,} 个参数")
    print(f"LoRA 总参数:           {A.size + B.size:,} 个")
    print(f"参数压缩比:            {W0.size / (A.size + B.size):.1f}x 减少")
    print()
    print("训练时：只更新 A 和 B，W0 完全冻结")
    print("推理时：W_eff = W0 + α/r · A·B （α 是缩放系数）")
    print()
    print(f"rank=8 时，可训练参数仅为原始的 {(A.size+B.size)/W0.size*100:.1f}%")


# ── 关键超参数说明 ─────────────────────────────────────────
def explain_hyperparams():
    print("\n" + "=" * 55)
    print("SFT + LoRA 关键超参数")
    print("=" * 55)

    params = {
        "LoRA rank (r)": {
            "典型值": "8 / 16 / 32 / 64",
            "说明": "越大表达能力越强，但显存越多。一般从 8 或 16 开始",
            "经验": "任务简单用 8，复杂任务用 32-64",
        },
        "LoRA alpha (α)": {
            "典型值": "16 / 32（通常 = 2×rank）",
            "说明": "缩放系数，控制 LoRA 更新的幅度",
            "经验": "alpha = 2 × rank 是常见默认",
        },
        "target_modules": {
            "典型值": "['q_proj', 'v_proj'] 或 'all-linear'",
            "说明": "对哪些层加 LoRA。加越多，效果越好但显存越多",
            "经验": "至少要包含 q_proj 和 v_proj",
        },
        "learning_rate": {
            "典型值": "1e-4 ~ 3e-4（比全量微调高 10 倍）",
            "说明": "LoRA 参数少，可以用更大的学习率",
            "经验": "2e-4 是常见起点，配合 cosine 调度",
        },
        "num_train_epochs": {
            "典型值": "1 ~ 5",
            "说明": "数据少时可以多 epoch，数据多时 1 epoch 就够",
            "经验": "超过 3 epoch 容易过拟合，监控 eval loss",
        },
        "per_device_train_batch_size": {
            "典型值": "1 ~ 4（小显存用 1，配合 gradient_accumulation）",
            "说明": "实际批大小 = batch_size × gradient_accumulation_steps",
            "经验": "等效批大小建议 16~128",
        },
        "lora_dropout": {
            "典型值": "0.05 ~ 0.1",
            "说明": "LoRA 层的 dropout，防止过拟合",
            "经验": "数据少时用 0.1，数据多时用 0.05",
        },
    }

    for name, info in params.items():
        print(f"\n  【{name}】")
        print(f"    典型值: {info['典型值']}")
        print(f"    说明:   {info['说明']}")
        print(f"    经验:   {info['经验']}")


# ── 完整 LoRA SFT 训练代码（需要 GPU 运行）────────────────
TRAINING_CODE = '''
"""
完整 LoRA SFT 训练示例
模型：Qwen/Qwen2.5-0.5B-Instruct（约 1GB，入门友好）
显存需求：~2GB（LoRA FP16）
运行：python demo/13_sft_lora.py --train
"""
import torch
from datasets import Dataset
from transformers import AutoTokenizer, AutoModelForCausalLM, TrainingArguments
from peft import LoraConfig, get_peft_model, TaskType
from trl import SFTTrainer, DataCollatorForCompletionOnlyLM

# ── 1. 准备数据集（使用 Demo 12 生成的数据）─────────────────
def load_dataset(path="sft_dataset.jsonl"):
    import json
    data = []
    with open(path) as f:
        for line in f:
            data.append(json.loads(line))
    return Dataset.from_list(data)

# ── 2. 加载模型和 Tokenizer ──────────────────────────────
MODEL_NAME = "Qwen/Qwen2.5-0.5B-Instruct"

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, trust_remote_code=True)
tokenizer.pad_token = tokenizer.eos_token
tokenizer.padding_side = "right"  # 训练时 padding 在右边

model = AutoModelForCausalLM.from_pretrained(
    MODEL_NAME,
    torch_dtype=torch.float16,   # FP16 推理
    device_map="auto",           # 自动分配 GPU/CPU
    trust_remote_code=True,
)

# ── 3. 配置 LoRA ─────────────────────────────────────────
lora_config = LoraConfig(
    task_type=TaskType.CAUSAL_LM,
    r=8,                          # LoRA 秩
    lora_alpha=16,                # 缩放系数（建议 2×r）
    lora_dropout=0.05,
    target_modules=[              # Qwen2.5 的注意力层名称
        "q_proj", "k_proj", "v_proj", "o_proj",
        "gate_proj", "up_proj", "down_proj",  # MLP 层（可选，加了效果更好）
    ],
    bias="none",                  # 不训练 bias
)

model = get_peft_model(model, lora_config)
model.print_trainable_parameters()
# 输出示例：trainable params: 3,407,872 || all params: 498,432,000 || trainable%: 0.68%

# ── 4. 训练参数 ───────────────────────────────────────────
training_args = TrainingArguments(
    output_dir="./outputs/lora-sft",
    num_train_epochs=3,
    per_device_train_batch_size=2,
    gradient_accumulation_steps=8,   # 等效 batch_size = 2×8 = 16
    learning_rate=2e-4,
    lr_scheduler_type="cosine",
    warmup_ratio=0.05,
    fp16=True,
    logging_steps=10,
    save_strategy="epoch",
    evaluation_strategy="epoch",
    load_best_model_at_end=True,
    report_to="none",               # 改为 "wandb" 可开启实验追踪
)

# ── 5. 启动 SFTTrainer ────────────────────────────────────
dataset = load_dataset()
train_dataset = dataset.select(range(int(len(dataset) * 0.9)))
eval_dataset  = dataset.select(range(int(len(dataset) * 0.9), len(dataset)))

trainer = SFTTrainer(
    model=model,
    args=training_args,
    train_dataset=train_dataset,
    eval_dataset=eval_dataset,
    tokenizer=tokenizer,
    # SFTTrainer 会自动处理 messages 格式（ChatML）
    max_seq_length=2048,
    dataset_kwargs={"skip_prepare_dataset": False},
)

trainer.train()

# ── 6. 保存 LoRA Adapter（不保存完整模型）───────────────────
model.save_pretrained("./outputs/lora-adapter")
tokenizer.save_pretrained("./outputs/lora-adapter")
print("✅ LoRA adapter 已保存到 ./outputs/lora-adapter")

# ── 7. （可选）合并 LoRA 权重为完整模型 ─────────────────────
from peft import PeftModel

base_model = AutoModelForCausalLM.from_pretrained(
    MODEL_NAME, torch_dtype=torch.float16, trust_remote_code=True
)
merged_model = PeftModel.from_pretrained(base_model, "./outputs/lora-adapter")
merged_model = merged_model.merge_and_unload()  # 合并 ΔW 到 W0
merged_model.save_pretrained("./outputs/merged-model")
print("✅ 合并后的完整模型已保存到 ./outputs/merged-model")

# ── 8. （可选）推送到 HuggingFace Hub ────────────────────
# merged_model.push_to_hub("your-username/your-model-name")
# tokenizer.push_to_hub("your-username/your-model-name")
'''

# ── QLoRA 对比说明 ─────────────────────────────────────────
def explain_qlora():
    print("\n" + "=" * 55)
    print("QLoRA vs LoRA 对比")
    print("=" * 55)
    print("""
  LoRA（默认）:
    - 基座模型: FP16（每参数 2 bytes）
    - Adapter:  FP32（每参数 4 bytes）
    - 0.5B 模型显存: ~1.5GB
    - 适合: 有 8GB+ 显存的 GPU

  QLoRA（量化 LoRA）:
    - 基座模型: 4-bit NF4 量化（每参数 0.5 bytes）
    - Adapter:  BF16（每参数 2 bytes）
    - 0.5B 模型显存: ~0.6GB
    - 适合: 显存紧张（4GB GPU 或 CPU）

  QLoRA 关键代码差异:
    from transformers import BitsAndBytesConfig
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",       # NormalFloat4，比 int4 效果好
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_use_double_quant=True,  # 双重量化进一步压缩
    )
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME, quantization_config=bnb_config, ...
    )
    """)


# ── 常见问题排查 ───────────────────────────────────────────
def common_issues():
    print("\n" + "=" * 55)
    print("常见问题 & 解决方案")
    print("=" * 55)
    issues = [
        ("CUDA OOM（显存不足）",
         "→ 减小 batch_size / 增大 gradient_accumulation_steps\n"
         "   → 改用 QLoRA（load_in_4bit=True）\n"
         "   → 减小 max_seq_length（2048→512）"),

        ("Loss 不下降",
         "→ 检查数据格式是否正确（messages 字段）\n"
         "   → 提高 learning_rate（1e-4→3e-4）\n"
         "   → 检查 target_modules 是否匹配模型层名"),

        ("训练后模型回答变差",
         "→ 数据质量问题，检查 output 字段内容\n"
         "   → epoch 过多导致过拟合，减少 epoch\n"
         "   → 学习率过高，降低 10 倍试试"),

        ("tokenizer 报 pad_token 警告",
         "→ tokenizer.pad_token = tokenizer.eos_token\n"
         "   → tokenizer.padding_side = 'right'"),

        ("Llama/Mistral 等模型找不到 target_modules",
         "→ 不同架构层名不同，运行：\n"
         "   print([n for n, _ in model.named_modules()])\n"
         "   查找包含 'proj' 或 'linear' 的层名"),
    ]
    for problem, solution in issues:
        print(f"\n  ❓ {problem}")
        print(f"     {solution}")


# ── 主程序 ────────────────────────────────────────────────
if __name__ == "__main__":
    import sys

    lora_concept_demo()
    explain_hyperparams()
    explain_qlora()
    common_issues()

    print("\n" + "=" * 55)
    print("完整训练代码预览")
    print("=" * 55)
    print("（需要 GPU + 依赖包，查看 TRAINING_CODE 变量）")
    print()
    print("  # 安装依赖")
    print("  pip install transformers trl peft accelerate bitsandbytes datasets")
    print()
    print("  # 准备数据（先运行 Demo 12）")
    print("  python demo/12_sft_data_prep.py")
    print()
    print("  # 查看完整训练代码")
    print("  python -c \"import demo.13_sft_lora as m; print(m.TRAINING_CODE)\"")

    if "--check-deps" in sys.argv:
        ok = check_dependencies()
        if ok:
            print("\n✅ 所有依赖已安装，可以开始训练")
