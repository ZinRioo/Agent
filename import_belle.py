"""
从 HuggingFace 下载 BelleGroup/train_1M_CN 前 3000 条，
直接写入项目知识库（与 rebuild_kb.py 格式一致）。

用法：
    python import_belle.py

环境变量（可选，国内镜像加速）：
    set HF_ENDPOINT=https://hf-mirror.com
"""
from __future__ import annotations

import hashlib
import os

from datasets import load_dataset

from kb_config import embed, get_db_client, _make_schema, KB_COLLECTION

# ── 配置 ─────────────────────────────────────────────────
DATASET_NAME = "BelleGroup/train_1M_CN"
NUM_ROWS     = 10000
BATCH_SIZE   = 2000         # 每批从数据集加载的行数
EMBED_BATCH  = 50           # 每次 embed 的条数（控制内存峰值）
CATEGORY     = "belle_qa"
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


CHUNK_SIZE = 500   # 每个 chunk 最大字符数（问题部分不切，只切过长的答案）


def build_rows(idx: int, instruction: str, output: str) -> list[dict]:
    """
    把一条 BELLE 数据转为 KB chunk 列表。
    - 答案较短（问+答 <= CHUNK_SIZE）：整体一个 chunk
    - 答案过长：问题保留在每个 chunk 开头，答案按 CHUNK_SIZE 切分
    """
    instruction = instruction.strip()
    output = output.strip()
    prefix = f"问：{instruction}\n答："
    doc_id = make_doc_id(idx)
    rows = []

    if len(prefix) + len(output) <= CHUNK_SIZE:
        # 短文本：整体一个 chunk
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
        # 长答案：每个 chunk 保留问题前缀 + 部分答案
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


def main():
    # 镜像加速（如未设置环境变量，这里兜底）
    if not os.environ.get("HF_ENDPOINT"):
        os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"

    client = get_db_client()
    ensure_kb_collection(client)

    existing = load_existing_belle(client)
    print(f"[已有] 知识库中现有 {len(existing)} 条 belle chunk")

    skipped = inserted = updated = unchanged = 0
    num_chunks = (NUM_ROWS + BATCH_SIZE - 1) // BATCH_SIZE

    for chunk_idx in range(num_chunks):
        start = chunk_idx * BATCH_SIZE
        end   = min(start + BATCH_SIZE, NUM_ROWS)

        print(f"\n[批次 {chunk_idx+1}/{num_chunks}] 加载数据集第 {start}~{end} 条...")
        ds = load_dataset(DATASET_NAME, split=f"train[{start}:{end}]")

        # 构建本批次所有 chunk
        rows_buffer: list[dict] = []
        for i, row in enumerate(ds, start=start):
            instruction = (row.get("instruction") or "").strip()
            output      = (row.get("output") or "").strip()
            if not instruction or not output:
                skipped += 1
                continue
            rows_buffer.extend(build_rows(i, instruction, output))

        # 分类：新增 / 内容变化 / 未变化
        to_insert, to_update = [], []
        for r in rows_buffer:
            old_hash = existing.get(r["id"])
            if old_hash is None:
                to_insert.append(r)
            elif old_hash != r["content_hash"]:
                to_update.append(r)
            else:
                unchanged += 1

        if to_update:
            client.delete(KB_COLLECTION, ids=[r["id"] for r in to_update])

        upsert_rows = to_insert + to_update
        if upsert_rows:
            # 分小批 embed，控制内存峰值
            for j in range(0, len(upsert_rows), EMBED_BATCH):
                mini = upsert_rows[j: j + EMBED_BATCH]
                vectors = embed([r["text"] for r in mini])
                for r, vec in zip(mini, vectors):
                    r["vector"] = vec
                client.insert(KB_COLLECTION, mini)
            inserted += len(to_insert)
            updated  += len(to_update)

        print(f"  本批结果：新增 {len(to_insert)}  更新 {len(to_update)}  未变化 {unchanged}  空行 {skipped}")
        print(f"  累计：新增 {inserted}  更新 {updated}")

        # 释放本批次内存
        del ds, rows_buffer, to_insert, to_update, upsert_rows

    print(f"\n[完成] 新增 {inserted} 条，更新 {updated} 条，未变化 {unchanged} 条，空行跳过 {skipped} 条")
    print("现在可以运行 python -m uvicorn app:app --reload --port 8000 启动服务")


if __name__ == "__main__":
    main()
