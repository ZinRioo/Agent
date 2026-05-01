"""
从 HuggingFace 下载 BelleGroup/train_1M_CN 前 N 条，
直接写入项目知识库（与 rebuild_kb.py 格式一致）。

用法：
    python import_belle.py

环境变量（可选，国内镜像加速）：
    set HF_ENDPOINT=https://hf-mirror.com

内存优化：两阶段执行
  Phase 1 — 只加载 embedding 模型，编码全部文本，向量写入临时文件，释放模型
  Phase 2 — 加载向量库，从临时文件读向量，批量 insert，删除临时文件
"""
from __future__ import annotations

import gc
import hashlib
import os
import pickle
import tempfile

import numpy as np
from datasets import load_dataset

from kb_config import embed, get_db_client, _make_schema, KB_COLLECTION

# ── 配置 ─────────────────────────────────────────────────
DATASET_NAME = "BelleGroup/train_1M_CN"
NUM_ROWS     = 2000
BATCH_SIZE   = 500          # 每批从数据集加载的行数
EMBED_BATCH  = 20           # 每次 embed 的条数（控制内存峰值）
CATEGORY     = "belle_qa"
CHUNK_SIZE   = 500          # 每个 chunk 最大字符数
# ─────────────────────────────────────────────────────────


def make_doc_id(idx: int) -> str:
    raw = f"belle_{idx}"
    digest = hashlib.md5(raw.encode()).hexdigest()[:8]
    return f"belle_{idx:05d}_{digest}"


def make_content_hash(text: str) -> str:
    return hashlib.md5(text.encode("utf-8")).hexdigest()


def ensure_kb_collection(client):
    if not client.has_collection(KB_COLLECTION):
        schema, index_params = _make_schema(client)
        client.create_collection(KB_COLLECTION, schema=schema, index_params=index_params)
        print(f"[创建集合] {KB_COLLECTION}")
    else:
        print(f"[使用已有集合] {KB_COLLECTION}")


def load_existing_belle(client) -> dict[str, str]:
    """返回已存在的 belle chunk：{chunk_id: content_hash}"""
    if not client.has_collection(KB_COLLECTION):
        return {}
    rows = client.query(
        KB_COLLECTION,
        output_fields=["id", "content_hash", "source_type"],
    )
    return {
        r["id"]: r.get("content_hash", "")
        for r in rows
        if r.get("source_type") == "huggingface"
    }


def build_rows(idx: int, instruction: str, output: str) -> list[dict]:
    instruction = instruction.strip()
    output = output.strip()
    prefix = f"问：{instruction}\n答："
    doc_id = make_doc_id(idx)
    rows = []

    if len(prefix) + len(output) <= CHUNK_SIZE:
        text = prefix + output
        rows.append({
            "id":           f"{doc_id}_c0",
            "doc_id":       doc_id,
            "chunk_index":  0,
            "content_hash": make_content_hash(text),
            "text":         text,
            "topic":        "通用问答",
            "category":     CATEGORY,
            "title":        instruction[:40],
            "source_type":  "huggingface",
            "source_path":  DATASET_NAME,
        })
    else:
        max_ans = CHUNK_SIZE - len(prefix)
        chunk_idx = 0
        pos = 0
        while pos < len(output):
            piece = output[pos: pos + max_ans]
            text = prefix + piece
            rows.append({
                "id":           f"{doc_id}_c{chunk_idx}",
                "doc_id":       doc_id,
                "chunk_index":  chunk_idx,
                "content_hash": make_content_hash(text),
                "text":         text,
                "topic":        "通用问答",
                "category":     CATEGORY,
                "title":        instruction[:40],
                "source_type":  "huggingface",
                "source_path":  DATASET_NAME,
            })
            pos += max_ans
            chunk_idx += 1

    return rows


def phase1_encode(existing: dict[str, str], tmp_rows_path: str, tmp_vecs_path: str) -> dict:
    """Phase 1：加载数据集 + 编码，结果写临时文件，返回统计信息。"""
    skipped = unchanged = 0
    to_delete_ids: list[str] = []
    all_rows: list[dict] = []    # 不含 vector 字段
    all_vecs: list[list[float]] = []

    num_batches = (NUM_ROWS + BATCH_SIZE - 1) // BATCH_SIZE

    for batch_idx in range(num_batches):
        start = batch_idx * BATCH_SIZE
        end   = min(start + BATCH_SIZE, NUM_ROWS)
        print(f"\n[Phase1 批次 {batch_idx+1}/{num_batches}] 加载第 {start}~{end} 条...")

        ds = load_dataset(DATASET_NAME, split=f"train[{start}:{end}]")

        rows_buffer: list[dict] = []
        for i, row in enumerate(ds, start=start):
            instruction = (row.get("instruction") or "").strip()
            output      = (row.get("output") or "").strip()
            if not instruction or not output:
                skipped += 1
                continue
            rows_buffer.extend(build_rows(i, instruction, output))

        del ds
        gc.collect()

        # 过滤：新增 / 变化 / 未变化
        upsert_buffer: list[dict] = []
        for r in rows_buffer:
            old_hash = existing.get(r["id"])
            if old_hash is None:
                upsert_buffer.append(r)
            elif old_hash != r["content_hash"]:
                to_delete_ids.append(r["id"])
                upsert_buffer.append(r)
            else:
                unchanged += 1

        del rows_buffer

        # embed
        for j in range(0, len(upsert_buffer), EMBED_BATCH):
            mini = upsert_buffer[j: j + EMBED_BATCH]
            vecs = embed([r["text"] for r in mini])
            all_rows.extend(mini)
            all_vecs.extend(vecs)

        del upsert_buffer
        gc.collect()
        print(f"  累计待写入: {len(all_rows)} chunks")

    # 写临时文件
    with open(tmp_rows_path, "wb") as f:
        pickle.dump(all_rows, f)
    np.save(tmp_vecs_path, np.array(all_vecs, dtype=np.float32))
    print(f"\n[Phase1 完成] 编码 {len(all_rows)} chunks，写入临时文件")

    return {
        "skipped": skipped,
        "unchanged": unchanged,
        "to_delete_ids": to_delete_ids,
        "total_upsert": len(all_rows),
    }


def phase2_insert(tmp_rows_path: str, tmp_vecs_path: str, stats: dict):
    """Phase 2：释放 embedding 模型后，写入向量库。"""
    # 释放 embedding 模型
    import kb_config
    kb_config._model = None
    gc.collect()
    print("\n[Phase2] embedding 模型已释放，开始写入向量库...")

    client = get_db_client()
    ensure_kb_collection(client)

    # 删除需要更新的旧 chunk
    if stats["to_delete_ids"]:
        client.delete(KB_COLLECTION, ids=stats["to_delete_ids"])
        print(f"  删除旧 chunk: {len(stats['to_delete_ids'])} 条")

    # 读临时文件
    with open(tmp_rows_path, "rb") as f:
        all_rows: list[dict] = pickle.load(f)
    all_vecs: np.ndarray = np.load(tmp_vecs_path)

    # 分批 insert
    INSERT_BATCH = 200
    for j in range(0, len(all_rows), INSERT_BATCH):
        batch_rows = all_rows[j: j + INSERT_BATCH]
        batch_vecs = all_vecs[j: j + INSERT_BATCH]
        for r, vec in zip(batch_rows, batch_vecs):
            r["vector"] = vec.tolist()
        client.insert(KB_COLLECTION, batch_rows)
        print(f"  已写入 {min(j + INSERT_BATCH, len(all_rows))}/{len(all_rows)}")

    print(f"\n[Phase2 完成] 写入 {len(all_rows)} chunks")


def main():
    if not os.environ.get("HF_ENDPOINT"):
        os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"

    # 提前查已有 belle 数据（查完后释放 client，节省内存）
    client = get_db_client()
    existing = load_existing_belle(client)
    print(f"[已有] 知识库中现有 {len(existing)} 条 belle chunk")

    # 释放向量库 client，让 Phase1 期间内存只有 embedding 模型
    import kb_config
    kb_config._client = None
    del client
    gc.collect()

    # 临时文件
    tmp_dir = tempfile.gettempdir()
    tmp_rows_path = os.path.join(tmp_dir, "belle_rows.pkl")
    tmp_vecs_path = os.path.join(tmp_dir, "belle_vecs.npy")

    try:
        stats = phase1_encode(existing, tmp_rows_path, tmp_vecs_path)
        del existing
        gc.collect()

        phase2_insert(tmp_rows_path, tmp_vecs_path, stats)

        print(
            f"\n[汇总] 新增+更新 {stats['total_upsert']} 条，"
            f"未变化 {stats['unchanged']} 条，空行跳过 {stats['skipped']} 条"
        )
    finally:
        for p in (tmp_rows_path, tmp_vecs_path):
            if os.path.exists(p):
                os.remove(p)

    print("现在可以运行 python -m uvicorn app:app --reload --port 8000 启动服务")


if __name__ == "__main__":
    main()
