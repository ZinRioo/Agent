"""
轻量级 FAISS 向量数据库客户端。

持久化结构（每个 collection）：
  faiss_db/{name}/index.faiss  — FAISS 向量索引
  faiss_db/{name}/docs.pkl     — 元数据列表（与向量位置一一对应）
"""
from __future__ import annotations

import os
import pickle

import faiss
import numpy as np


class FaissClient:
    def __init__(self, db_dir: str, default_dim: int = 512):
        self.db_dir = db_dir
        self.default_dim = default_dim
        os.makedirs(db_dir, exist_ok=True)
        self._cache: dict[str, dict] = {}   # name -> {"index": faiss.Index, "docs": list[dict]}

    # ── 持久化 ────────────────────────────────────────────────────

    def _idx_path(self, name: str) -> str:
        return os.path.join(self.db_dir, name, "index.faiss")

    def _docs_path(self, name: str) -> str:
        return os.path.join(self.db_dir, name, "docs.pkl")

    def _parents_path(self, name: str) -> str:
        return os.path.join(self.db_dir, name, "parents.pkl")

    def _load(self, name: str) -> dict | None:
        if name in self._cache:
            return self._cache[name]
        if not os.path.exists(self._idx_path(name)):
            return None
        index = faiss.read_index(self._idx_path(name))
        with open(self._docs_path(name), "rb") as f:
            docs = pickle.load(f)
        self._cache[name] = {"index": index, "docs": docs}
        return self._cache[name]

    def _save(self, name: str):
        col = self._cache.get(name)
        if col is None:
            return
        col_dir = os.path.join(self.db_dir, name)
        os.makedirs(col_dir, exist_ok=True)
        faiss.write_index(col["index"], self._idx_path(name))
        with open(self._docs_path(name), "wb") as f:
            pickle.dump(col["docs"], f)

    # ── 公开接口 ──────────────────────────────────────────────────

    def has_collection(self, name: str) -> bool:
        return os.path.exists(self._idx_path(name))

    def create_collection(self, name: str, schema=None, index_params=None, **kwargs):
        """schema/index_params 仅作兼容占位，FAISS 不需要。"""
        index = faiss.IndexFlatIP(self.default_dim)  # 内积 = 余弦（向量已 L2 归一化）
        self._cache[name] = {"index": index, "docs": []}
        self._save(name)

    def insert(self, name: str, rows: list[dict]):
        col = self._load(name)
        if col is None:
            raise ValueError(f"Collection '{name}' not found. Call create_collection first.")

        vecs, metas = [], []
        for row in rows:
            row = dict(row)          # 复制，不修改调用方数据
            vec = row.pop("vector", None)
            if vec is None:
                continue
            vecs.append(vec)
            metas.append(row)

        if not vecs:
            return

        col["index"].add(np.array(vecs, dtype=np.float32))
        col["docs"].extend(metas)
        self._save(name)

    def delete(self, name: str, ids: list[str]):
        col = self._load(name)
        if col is None or not ids:
            return

        id_set = set(ids)
        survivors = [
            (i, doc) for i, doc in enumerate(col["docs"])
            if doc.get("id") not in id_set
        ]
        if len(survivors) == len(col["docs"]):
            return  # 没有需要删除的条目

        # 重建索引（删除不频繁，重建开销可接受）
        new_index = faiss.IndexFlatIP(col["index"].d)
        if survivors:
            idxs = [i for i, _ in survivors]
            vecs = np.vstack([col["index"].reconstruct(i) for i in idxs])
            new_index.add(vecs)

        col["index"] = new_index
        col["docs"] = [doc for _, doc in survivors]
        self._save(name)

    def query(self, name: str, filter: str = None, output_fields: list | None = None) -> list[dict]:
        """
        返回 collection 中所有文档。
        filter 参数仅作占位（传入值均为 'id != ""'，即取全量），不做实际过滤。
        """
        col = self._load(name)
        if col is None:
            return []
        docs = col["docs"]
        if output_fields:
            return [{k: doc.get(k) for k in output_fields} for doc in docs]
        return [dict(doc) for doc in docs]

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
        """
        col = self._load(name)
        if col is None or not col["docs"]:
            return [[]]

        k = min(limit, len(col["docs"]))
        scores, indices = col["index"].search(np.array(vectors, dtype=np.float32), k)

        results = []
        for q in range(len(vectors)):
            hits = []
            for r in range(k):
                pos = int(indices[q][r])
                if pos == -1:
                    continue
                doc = col["docs"][pos]
                entity = (
                    {f: doc.get(f) for f in output_fields}
                    if output_fields
                    else dict(doc)
                )
                hits.append({
                    "id":       doc.get("id", ""),
                    "distance": float(scores[q][r]),
                    "entity":   entity,
                })
            results.append(hits)

        return results

    def get_collection_stats(self, name: str) -> dict:
        col = self._load(name)
        return {"row_count": len(col["docs"]) if col else 0}

    # ── 父块侧表（无向量，仅元数据）────────────────────────────────

    def insert_parents(self, name: str, parents: list[dict]):
        """将父块 dict 列表存入 parents.pkl（以 id 为键，增量合并）。"""
        path = self._parents_path(name)
        col_dir = os.path.join(self.db_dir, name)
        os.makedirs(col_dir, exist_ok=True)
        store: dict[str, dict] = {}
        if os.path.exists(path):
            with open(path, "rb") as f:
                store = pickle.load(f)
        for p in parents:
            store[p["id"]] = p
        with open(path, "wb") as f:
            pickle.dump(store, f)

    def get_parents(self, name: str, ids: list[str]) -> dict[str, dict]:
        """批量查询父块，返回 {parent_id: parent_doc}。"""
        path = self._parents_path(name)
        if not os.path.exists(path):
            return {}
        with open(path, "rb") as f:
            store: dict[str, dict] = pickle.load(f)
        return {pid: store[pid] for pid in ids if pid in store}

    def delete_parents_by_doc_id(self, name: str, doc_ids: list[str]):
        """删除属于指定 doc_id 的所有父块。"""
        path = self._parents_path(name)
        if not os.path.exists(path):
            return
        with open(path, "rb") as f:
            store: dict[str, dict] = pickle.load(f)
        target = set(doc_ids)
        to_del = [pid for pid, p in store.items() if p.get("doc_id") in target]
        if not to_del:
            return
        for pid in to_del:
            del store[pid]
        with open(path, "wb") as f:
            pickle.dump(store, f)
