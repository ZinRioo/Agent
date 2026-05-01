"""
ChromaDB 向量数据库客户端。

持久化结构（PersistentClient）：
  chroma_db/   — ChromaDB 数据目录（SQLite + HNSW 磁盘索引）

父块侧表（无向量）仍使用 pickle 文件：
  chroma_db/{collection_name}/parents.pkl
"""
from __future__ import annotations

import os
import pickle

import chromadb


class ChromaClient:
    def __init__(self, db_dir: str, default_dim: int = 512):
        self.db_dir = db_dir
        self.default_dim = default_dim
        os.makedirs(db_dir, exist_ok=True)
        self._client = chromadb.PersistentClient(path=db_dir)

    # ── 父块侧表路径 ────────────────────────────────────────────────

    def _parents_path(self, name: str) -> str:
        col_dir = os.path.join(self.db_dir, name)
        os.makedirs(col_dir, exist_ok=True)
        return os.path.join(col_dir, "parents.pkl")

    # ── 公开接口 ──────────────────────────────────────────────────

    def has_collection(self, name: str) -> bool:
        try:
            self._client.get_collection(name)
            return True
        except Exception:
            return False

    def create_collection(self, name: str, schema=None, index_params=None, **kwargs):
        """schema/index_params 仅作兼容占位。使用余弦相似度空间。"""
        self._client.get_or_create_collection(
            name,
            metadata={"hnsw:space": "cosine"},
        )

    def _get_col(self, name: str):
        return self._client.get_or_create_collection(
            name,
            metadata={"hnsw:space": "cosine"},
        )

    def insert(self, name: str, rows: list[dict]):
        if not rows:
            return
        col = self._get_col(name)

        ids, embeddings, metadatas, documents = [], [], [], []
        for row in rows:
            row = dict(row)
            vec = row.pop("vector", None)
            if vec is None:
                continue
            # ChromaDB metadata 不接受 None 值
            meta = {k: (v if v is not None else "") for k, v in row.items() if k != "text"}
            ids.append(row["id"])
            embeddings.append(vec)
            metadatas.append(meta)
            documents.append(row.get("text", ""))

        if ids:
            col.upsert(ids=ids, embeddings=embeddings, metadatas=metadatas, documents=documents)

    def delete(self, name: str, ids: list[str]):
        if not ids:
            return
        col = self._get_col(name)
        col.delete(ids=ids)

    def query(self, name: str, filter: str = None, output_fields: list | None = None) -> list[dict]:
        """
        返回 collection 中所有文档（filter 参数仅作兼容占位）。
        """
        if not self.has_collection(name):
            return []
        col = self._get_col(name)
        total = col.count()
        if total == 0:
            return []

        result = col.get(
            limit=total,
            include=["metadatas", "documents"],
        )

        rows = []
        for i, doc_id in enumerate(result["ids"]):
            row = {"id": doc_id}
            row.update(result["metadatas"][i] or {})
            row["text"] = result["documents"][i] if result["documents"] else ""
            rows.append(row)

        if output_fields:
            return [{k: r.get(k) for k in output_fields} for r in rows]
        return rows

    def search(
        self,
        name: str,
        vectors: list,
        limit: int,
        output_fields: list | None = None,
    ) -> list[list[dict]]:
        """
        向量检索，返回格式：
        [[{"id": str, "distance": float, "entity": {...}}, ...], ...]

        ChromaDB cosine distance ∈ [0, 2]（0=完全相似），
        转为 score = 1 - distance（越大越相似）。
        """
        if not self.has_collection(name):
            return [[]]
        col = self._get_col(name)
        total = col.count()
        if total == 0:
            return [[]]

        k = min(limit, total)
        result = col.query(
            query_embeddings=vectors,
            n_results=k,
            include=["metadatas", "distances", "documents"],
        )

        all_results = []
        for q in range(len(vectors)):
            hits = []
            q_ids       = result["ids"][q]
            q_dists     = result["distances"][q]
            q_metas     = result["metadatas"][q]
            q_docs      = result["documents"][q] if result["documents"] else [""] * len(q_ids)
            for i, doc_id in enumerate(q_ids):
                meta = dict(q_metas[i] or {})
                meta["text"] = q_docs[i]
                entity = (
                    {f: meta.get(f) for f in output_fields}
                    if output_fields
                    else meta
                )
                hits.append({
                    "id":       doc_id,
                    "distance": 1.0 - float(q_dists[i]),   # 转为 similarity score
                    "entity":   entity,
                })
            all_results.append(hits)

        return all_results

    def get_collection_stats(self, name: str) -> dict:
        if not self.has_collection(name):
            return {"row_count": 0}
        return {"row_count": self._get_col(name).count()}

    # ── 父块侧表（无向量，仅元数据）────────────────────────────────

    def insert_parents(self, name: str, parents: list[dict]):
        path = self._parents_path(name)
        store: dict[str, dict] = {}
        if os.path.exists(path):
            with open(path, "rb") as f:
                store = pickle.load(f)
        for p in parents:
            store[p["id"]] = p
        with open(path, "wb") as f:
            pickle.dump(store, f)

    def get_parents(self, name: str, ids: list[str]) -> dict[str, dict]:
        path = self._parents_path(name)
        if not os.path.exists(path):
            return {}
        with open(path, "rb") as f:
            store: dict[str, dict] = pickle.load(f)
        return {pid: store[pid] for pid in ids if pid in store}

    def delete_parents_by_doc_id(self, name: str, doc_ids: list[str]):
        path = self._parents_path(name)
        if not os.path.exists(path):
            return
        with open(path, "rb") as f:
            store: dict[str, dict] = pickle.load(f)
        target = set(doc_ids)
        to_del = [pid for pid, p in store.items() if p.get("doc_id") in target]
        for pid in to_del:
            del store[pid]
        with open(path, "wb") as f:
            pickle.dump(store, f)
