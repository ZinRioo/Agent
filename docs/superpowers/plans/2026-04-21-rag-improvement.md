# RAG 效果提升 Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 通过 jieba 词级 BM25、Query Rewriting、父子块三项改动将 hit_score 从 0.820 提升至 0.90+，confidence 从 0.761 提升至 0.85+。

**Architecture:** 三项改动相互正交：(1) jieba 替换字符级分词改善关键词检索；(2) Query Rewriting 在 HybridRetriever.search 入口加一次 LLM 改写，原始 query 和改写 query 并行检索后 RRF 融合；(3) 父子块将长文档切成两级，子块检索、父块生成，父块通过 FaissClient.get_by_ids 从 meta_store 取回。

**Tech Stack:** Python, jieba, sentence-transformers, FAISS, DeepSeek API (OpenAI SDK), pytest

---

## File Map

| 文件 | 变更内容 |
|------|---------|
| `rag_pipeline.py` | `_BM25` 换 jieba 分词；`HybridRetriever` 加 `llm/use_query_rewrite` 参数、`_rewrite_query()`、`_expand_to_parents()`；`chunk_document()` 改为自适应双层分块，返回 `(child_chunks, parent_chunks)` |
| `faiss_store.py` | `_load/_save` 支持 `meta.pkl`；新增 `insert_meta()`、`get_by_ids()`、`delete_meta_by_doc_ids()` |
| `rebuild_kb.py` | `build_chunks()` 返回 `(child_chunks, parent_chunks)`；`main()` 分开插入，删除时清理 meta |
| `app.py` | `HybridRetriever(...)` 实例化时传入 `llm=llm` |
| `tests/test_rag_pipeline.py` | 新建：BM25 + Query Rewriting + 父子块分块测试 |
| `tests/test_faiss_store.py` | 新建：insert_meta / get_by_ids / delete_meta_by_doc_ids 测试 |

---

## Task 1: jieba BM25 分词

**Files:**
- Modify: `rag_pipeline.py`（`_BM25.__init__` 和 `_BM25.score`）
- Create: `tests/test_rag_pipeline.py`

- [ ] **Step 1: 安装 jieba**

```bash
pip install jieba
```

预期输出：`Successfully installed jieba-x.x.x`

- [ ] **Step 2: 写失败测试**

新建 `tests/test_rag_pipeline.py`：

```python
"""Tests for rag_pipeline components."""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from rag_pipeline import _BM25


def test_bm25_jieba_scores_better_than_char():
    """jieba 分词后，完整词语的匹配分应高于字符级碎片匹配。"""
    corpus = ["年假天数规定", "报销标准说明", "绩效考核流程"]
    bm25 = _BM25(corpus)
    scores = bm25.score("年假")
    # "年假天数规定" 应得分最高
    assert scores[0] > scores[1]
    assert scores[0] > scores[2]


def test_bm25_zero_score_for_unrelated():
    corpus = ["年假天数规定", "报销标准说明"]
    bm25 = _BM25(corpus)
    scores = bm25.score("完全不相关的词汇xyz")
    assert all(s == 0.0 for s in scores)
```

- [ ] **Step 3: 运行测试，确认失败（因为还没改代码）**

```bash
cd E:\agent && python -m pytest tests/test_rag_pipeline.py::test_bm25_jieba_scores_better_than_char -v
```

预期：FAIL（字符级分词无法区分"年假"作为一个词）

- [ ] **Step 4: 修改 `rag_pipeline.py` 的 `_BM25` 类**

在文件顶部 `import` 区域加：

```python
import jieba
```

将 `_BM25.__init__` 中的：

```python
self._tok: list[list[str]] = [list(t) for t in corpus]
```

改为：

```python
self._tok: list[list[str]] = [jieba.lcut(t) for t in corpus]
```

将 `_BM25.score` 中的：

```python
q_tokens = list(query)
```

改为：

```python
q_tokens = jieba.lcut(query)
```

- [ ] **Step 5: 运行测试，确认通过**

```bash
python -m pytest tests/test_rag_pipeline.py -v
```

预期：PASSED

- [ ] **Step 6: Commit**

```bash
git add rag_pipeline.py tests/test_rag_pipeline.py
git commit -m "feat: replace char-level BM25 tokenization with jieba word-level"
```

---

## Task 2: Query Rewriting

**Files:**
- Modify: `rag_pipeline.py`（`HybridRetriever`）
- Modify: `app.py`（传入 `llm` 给 `HybridRetriever`）
- Modify: `tests/test_rag_pipeline.py`（追加测试）

- [ ] **Step 1: 在 `tests/test_rag_pipeline.py` 末尾追加失败测试**

```python
from unittest.mock import MagicMock


def test_rewrite_query_returns_string():
    """_rewrite_query 应返回非空字符串。"""
    from rag_pipeline import HybridRetriever

    mock_llm = MagicMock()
    mock_llm.chat.completions.create.return_value.choices[0].message.content = (
        "年假天数 带薪休假规定"
    )

    retriever = HybridRetriever(llm=mock_llm, use_query_rewrite=True, use_rerank=False)
    result = retriever._rewrite_query("员工能请几天年假")
    assert isinstance(result, str)
    assert len(result) > 0


def test_rewrite_query_skipped_when_no_llm():
    """llm=None 时 _rewrite_query 直接返回原始 query。"""
    from rag_pipeline import HybridRetriever

    retriever = HybridRetriever(llm=None, use_query_rewrite=True, use_rerank=False)
    result = retriever._rewrite_query("员工能请几天年假")
    assert result == "员工能请几天年假"
```

- [ ] **Step 2: 运行测试，确认失败**

```bash
python -m pytest tests/test_rag_pipeline.py::test_rewrite_query_returns_string -v
```

预期：FAIL（`HybridRetriever` 尚无 `llm` 参数）

- [ ] **Step 3: 修改 `HybridRetriever.__init__`**

将现有 `__init__` 签名：

```python
def __init__(
    self,
    alpha: float = 0.7,
    use_rerank: bool = True,
    reranker_model: str = "BAAI/bge-reranker-base",
):
```

改为：

```python
def __init__(
    self,
    alpha: float = 0.7,
    use_rerank: bool = True,
    reranker_model: str = "BAAI/bge-reranker-base",
    llm: OpenAI | None = None,
    use_query_rewrite: bool = True,
):
```

在 `__init__` 方法体末尾（`self._docs_cache` 赋值之后）追加：

```python
        self._llm             = llm
        self.use_query_rewrite = use_query_rewrite
```

- [ ] **Step 4: 在 `HybridRetriever` 类中新增 `_rewrite_query` 方法**

在 `reset_cache` 方法之后插入：

```python
    def _rewrite_query(self, query: str) -> str:
        """用 LLM 将口语化问句改写为检索友好的关键词串。llm=None 时返回原始 query。"""
        if self._llm is None:
            return query
        resp = self._llm.chat.completions.create(
            model="deepseek-chat",
            messages=[
                {
                    "role": "system",
                    "content": (
                        "将用户问题改写为 2-3 个适合文档检索的中文关键词串，"
                        "词组之间用空格分隔，只输出关键词串，不要任何解释。"
                    ),
                },
                {"role": "user", "content": query},
            ],
            max_tokens=30,
        )
        rewritten = resp.choices[0].message.content.strip()
        return rewritten if rewritten else query
```

- [ ] **Step 5: 修改 `HybridRetriever.search` 支持多 query 并行检索**

将现有 `search` 方法替换为：

```python
    def search(self, query: str, top_k: int = 5, rerank_top_n: int = 3) -> list[dict]:
        if not self._client.has_collection(KB_COLLECTION):
            return []

        queries = [query]
        if self.use_query_rewrite and self._llm:
            rewritten = self._rewrite_query(query)
            if rewritten and rewritten != query:
                queries.append(rewritten)

        seen_ids: set[str] = set()
        all_vec, all_bm25 = [], []

        for q in queries:
            for item in self._vector_search(q, top_k):
                did = item["doc"]["id"]
                if did not in seen_ids:
                    all_vec.append(item)
                    seen_ids.add(did)
            for item in self._bm25_search(q, top_k):
                did = item["doc"]["id"]
                if did not in seen_ids:
                    all_bm25.append(item)
                    seen_ids.add(did)

        fused = self._rrf_fuse(all_vec, all_bm25)

        if self.use_rerank and fused:
            return self._rerank(query, fused, rerank_top_n)
        return fused[:rerank_top_n]
```

- [ ] **Step 6: 修改 `app.py` 将 `llm` 传入 `HybridRetriever`**

将 `app.py` 第 43 行：

```python
hybrid_retriever = HybridRetriever(alpha=0.7, use_rerank=True)
```

改为：

```python
hybrid_retriever = HybridRetriever(alpha=0.7, use_rerank=True, llm=llm)
```

- [ ] **Step 7: 运行测试，确认通过**

```bash
python -m pytest tests/test_rag_pipeline.py -v
```

预期：全部 PASSED

- [ ] **Step 8: Commit**

```bash
git add rag_pipeline.py app.py tests/test_rag_pipeline.py
git commit -m "feat: add query rewriting to HybridRetriever for better retrieval coverage"
```

---

## Task 3: FaissClient 父块 meta 存储

**Files:**
- Modify: `faiss_store.py`
- Create: `tests/test_faiss_store.py`

- [ ] **Step 1: 写失败测试**

新建 `tests/test_faiss_store.py`：

```python
"""Tests for faiss_store FaissClient meta storage."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

import numpy as np
from faiss_store import FaissClient


def _make_client(tmp_path):
    client = FaissClient(str(tmp_path), default_dim=4)
    client.create_collection("test_col")
    return client


def test_insert_meta_and_get_by_ids(tmp_path):
    client = _make_client(tmp_path)
    client.insert_meta("test_col", [
        {"id": "parent_001", "doc_id": "doc1", "text": "这是父块内容"},
        {"id": "parent_002", "doc_id": "doc1", "text": "这是第二个父块"},
    ])
    results = client.get_by_ids("test_col", ["parent_001", "parent_002"])
    assert len(results) == 2
    texts = {r["id"]: r["text"] for r in results}
    assert texts["parent_001"] == "这是父块内容"
    assert texts["parent_002"] == "这是第二个父块"


def test_get_by_ids_missing_id_skipped(tmp_path):
    client = _make_client(tmp_path)
    client.insert_meta("test_col", [{"id": "p1", "text": "内容"}])
    results = client.get_by_ids("test_col", ["p1", "不存在的id"])
    assert len(results) == 1
    assert results[0]["id"] == "p1"


def test_meta_persisted_after_reload(tmp_path):
    client = _make_client(tmp_path)
    client.insert_meta("test_col", [{"id": "p1", "doc_id": "doc1", "text": "持久化测试"}])

    # 重新加载（清除内存缓存）
    client2 = FaissClient(str(tmp_path), default_dim=4)
    results = client2.get_by_ids("test_col", ["p1"])
    assert len(results) == 1
    assert results[0]["text"] == "持久化测试"


def test_delete_meta_by_doc_ids(tmp_path):
    client = _make_client(tmp_path)
    client.insert_meta("test_col", [
        {"id": "p1", "doc_id": "doc1", "text": "文档1父块"},
        {"id": "p2", "doc_id": "doc2", "text": "文档2父块"},
    ])
    client.delete_meta_by_doc_ids("test_col", {"doc1"})
    assert client.get_by_ids("test_col", ["p1"]) == []
    assert len(client.get_by_ids("test_col", ["p2"])) == 1


def test_meta_not_in_vector_search(tmp_path):
    """insert_meta 的条目不应出现在向量检索结果中。"""
    client = _make_client(tmp_path)
    vec = np.ones(4, dtype=np.float32)
    vec = vec / np.linalg.norm(vec)
    client.insert("test_col", [{"id": "child_001", "vector": vec.tolist(), "text": "子块"}])
    client.insert_meta("test_col", [{"id": "parent_001", "text": "父块"}])

    results = client.search("test_col", [vec.tolist()], limit=10)
    ids = [h["id"] for h in results[0]]
    assert "child_001" in ids
    assert "parent_001" not in ids
```

- [ ] **Step 2: 运行测试，确认失败**

```bash
python -m pytest tests/test_faiss_store.py -v
```

预期：FAIL（`insert_meta`、`get_by_ids`、`delete_meta_by_doc_ids` 不存在）

- [ ] **Step 3: 修改 `faiss_store.py` 支持 meta 存储**

在 `_docs_path` 方法之后新增：

```python
    def _meta_path(self, name: str) -> str:
        return os.path.join(self.db_dir, name, "meta.pkl")
```

将 `_load` 方法替换为：

```python
    def _load(self, name: str) -> dict | None:
        if name in self._cache:
            return self._cache[name]
        if not os.path.exists(self._idx_path(name)):
            return None
        index = faiss.read_index(self._idx_path(name))
        with open(self._docs_path(name), "rb") as f:
            docs = pickle.load(f)
        meta: dict[str, dict] = {}
        if os.path.exists(self._meta_path(name)):
            with open(self._meta_path(name), "rb") as f:
                meta = pickle.load(f)
        self._cache[name] = {"index": index, "docs": docs, "meta": meta}
        return self._cache[name]
```

将 `_save` 方法替换为：

```python
    def _save(self, name: str):
        col = self._cache.get(name)
        if col is None:
            return
        col_dir = os.path.join(self.db_dir, name)
        os.makedirs(col_dir, exist_ok=True)
        faiss.write_index(col["index"], self._idx_path(name))
        with open(self._docs_path(name), "wb") as f:
            pickle.dump(col["docs"], f)
        with open(self._meta_path(name), "wb") as f:
            pickle.dump(col["meta"], f)
```

将 `create_collection` 替换为：

```python
    def create_collection(self, name: str, schema=None, index_params=None, **kwargs):
        """schema/index_params 仅作兼容占位，FAISS 不需要。"""
        index = faiss.IndexFlatIP(self.default_dim)
        self._cache[name] = {"index": index, "docs": [], "meta": {}}
        self._save(name)
```

在 `get_collection_stats` 方法之后追加三个新方法：

```python
    def insert_meta(self, name: str, rows: list[dict]):
        """存储无向量的父块元数据，供 get_by_ids 查询，不进入 FAISS 索引。"""
        col = self._load(name)
        if col is None:
            raise ValueError(f"Collection '{name}' not found. Call create_collection first.")
        for row in rows:
            row = dict(row)
            row.pop("vector", None)
            col["meta"][row["id"]] = row
        self._save(name)

    def get_by_ids(self, name: str, ids: list[str]) -> list[dict]:
        """按 ID 列表从 meta 存储中批量查询父块。"""
        col = self._load(name)
        if col is None:
            return []
        return [dict(col["meta"][id_]) for id_ in ids if id_ in col["meta"]]

    def delete_meta_by_doc_ids(self, name: str, doc_ids: set[str]):
        """删除指定 doc_id 下的所有父块 meta 条目。"""
        col = self._load(name)
        if col is None:
            return
        to_delete = [id_ for id_, doc in col["meta"].items() if doc.get("doc_id") in doc_ids]
        for id_ in to_delete:
            del col["meta"][id_]
        if to_delete:
            self._save(name)
```

- [ ] **Step 4: 运行测试，确认通过**

```bash
python -m pytest tests/test_faiss_store.py -v
```

预期：全部 PASSED

- [ ] **Step 5: Commit**

```bash
git add faiss_store.py tests/test_faiss_store.py
git commit -m "feat: add meta store to FaissClient for parent chunk lookup"
```

---

## Task 4: 自适应父子块分块

**Files:**
- Modify: `rag_pipeline.py`（`chunk_document`）
- Modify: `tests/test_rag_pipeline.py`（追加测试）

- [ ] **Step 1: 在 `tests/test_rag_pipeline.py` 末尾追加失败测试**

```python
def test_chunk_document_short_doc_no_split():
    """短文档（≤300字）整条入库，返回空父块列表。"""
    from rag_pipeline import chunk_document

    doc = {"id": "doc1", "text": "这是一篇短文档，内容很简单。", "title": "短文档"}
    child_chunks, parent_chunks = chunk_document(doc)
    assert len(child_chunks) == 1
    assert len(parent_chunks) == 0
    assert child_chunks[0]["text"] == doc["text"]
    assert child_chunks[0].get("parent_chunk_id") is None


def test_chunk_document_long_doc_creates_parent_child():
    """长文档（>300字）产生子块和父块，子块有 parent_chunk_id。"""
    from rag_pipeline import chunk_document

    long_text = "这是一段很长的文档内容。" * 40  # ~480 字
    doc = {"id": "doc2", "text": long_text, "title": "长文档"}
    child_chunks, parent_chunks = chunk_document(doc)

    assert len(parent_chunks) >= 1
    assert len(child_chunks) >= 2
    # 所有子块都有 parent_chunk_id
    for child in child_chunks:
        assert child.get("parent_chunk_id") is not None
    # parent_chunk_id 都能在 parent_chunks 中找到
    parent_ids = {p["id"] for p in parent_chunks}
    for child in child_chunks:
        assert child["parent_chunk_id"] in parent_ids


def test_chunk_document_parent_covers_children():
    """父块文本长度应大于单个子块文本长度。"""
    from rag_pipeline import chunk_document

    long_text = "详细规定如下，具体内容包含多个方面。" * 30
    doc = {"id": "doc3", "text": long_text, "title": "长文档"}
    child_chunks, parent_chunks = chunk_document(doc)

    assert len(parent_chunks) > 0
    assert len(parent_chunks[0]["text"]) > len(child_chunks[0]["text"])
```

- [ ] **Step 2: 运行测试，确认失败**

```bash
python -m pytest tests/test_rag_pipeline.py::test_chunk_document_short_doc_no_split -v
```

预期：FAIL（`chunk_document` 返回 list，不是 tuple）

- [ ] **Step 3: 将 `rag_pipeline.py` 的 `chunk_document` 全部替换**

```python
def chunk_document(
    doc: dict,
    chunk_size: int = 150,
    overlap: int = 20,
    parent_chunk_size: int = 400,
    parent_overlap: int = 50,
    short_doc_threshold: int = 300,
) -> tuple[list[dict], list[dict]]:
    """
    自适应双层分块：
    - 短文档（原文 ≤ short_doc_threshold 字）：整条作为子块，无父块
    - 长文档（原文 > short_doc_threshold 字）：先切父块，再切子块，子块携带 parent_chunk_id

    返回：(child_chunks, parent_chunks)
      child_chunks : 参与向量检索的小块（含 vector 字段槽，由调用方填充）
      parent_chunks: 存入 meta store 的大块（无 vector）
    """
    text = doc["text"]
    base = {
        "doc_id":       doc["id"],
        "content_hash": doc.get("content_hash", ""),
        "topic":        doc.get("topic", ""),
        "category":     doc.get("category", ""),
        "title":        doc.get("title", ""),
        "source_type":  doc.get("source_type", ""),
        "source_path":  doc.get("source_path", ""),
    }

    def _cut(text: str, size: int, ovlp: int) -> list[str]:
        """滑动窗口切片，在自然标点处断句。"""
        pieces, start = [], 0
        while start < len(text):
            end = start + size
            piece = text[start:end]
            if end < len(text):
                for sep in ("。", "；", "，"):
                    pos = piece.rfind(sep)
                    if pos > size // 2:
                        piece = piece[: pos + 1]
                        break
            pieces.append(piece)
            advance = len(piece) - ovlp
            start += max(advance, 1)
        return pieces

    # 短文档：整条作为子块
    if len(text) <= short_doc_threshold:
        child = {**base, "id": f"{doc['id']}_c000", "chunk_index": 0,
                 "text": text, "parent_chunk_id": None}
        print(f"  {doc['id']} ({doc['title']}) -> 1 chunk (short doc)")
        return [child], []

    # 长文档：两级分块
    parent_texts = _cut(text, parent_chunk_size, parent_overlap)
    parent_chunks: list[dict] = []
    child_chunks:  list[dict] = []

    for p_idx, p_text in enumerate(parent_texts):
        parent_id = f"{doc['id']}_p{p_idx:03d}"
        parent_chunks.append({**base, "id": parent_id, "chunk_index": p_idx, "text": p_text})

        child_texts = _cut(p_text, chunk_size, overlap)
        for c_idx, c_text in enumerate(child_texts):
            child_chunks.append({
                **base,
                "id":              f"{parent_id}_c{c_idx:03d}",
                "chunk_index":     p_idx * 1000 + c_idx,
                "text":            c_text,
                "parent_chunk_id": parent_id,
            })

    print(f"  {doc['id']} ({doc['title']}) -> {len(child_chunks)} child chunks, {len(parent_chunks)} parent chunks")
    return child_chunks, parent_chunks
```

- [ ] **Step 4: 运行测试，确认通过**

```bash
python -m pytest tests/test_rag_pipeline.py -v
```

预期：全部 PASSED

- [ ] **Step 5: Commit**

```bash
git add rag_pipeline.py tests/test_rag_pipeline.py
git commit -m "feat: adaptive two-level chunking (parent-child) for long documents"
```

---

## Task 5: HybridRetriever 父块扩展

**Files:**
- Modify: `rag_pipeline.py`（`HybridRetriever.search` 加 `_expand_to_parents`）
- Modify: `tests/test_rag_pipeline.py`（追加测试）

- [ ] **Step 1: 在 `tests/test_rag_pipeline.py` 末尾追加测试**

```python
def test_expand_to_parents_replaces_text(tmp_path):
    """_expand_to_parents 命中子块时，用父块文本替换 doc['text']。"""
    import numpy as np
    from faiss_store import FaissClient
    from kb_config import KB_COLLECTION
    from unittest.mock import patch

    client = FaissClient(str(tmp_path), default_dim=512)
    client.create_collection(KB_COLLECTION)
    client.insert_meta(KB_COLLECTION, [
        {"id": "doc1_p000", "doc_id": "doc1", "text": "这是完整的父块内容，包含更多上下文。"}
    ])

    retriever = HybridRetriever(use_rerank=False, llm=None)
    retriever._client = client

    results = [{"doc": {"id": "doc1_p000_c000", "text": "子块内容", "parent_chunk_id": "doc1_p000"}, "rrf_score": 0.9}]
    expanded = retriever._expand_to_parents(results)

    assert expanded[0]["doc"]["text"] == "这是完整的父块内容，包含更多上下文。"
    assert expanded[0]["doc"].get("_expanded") is True


def test_expand_to_parents_no_parent_id_unchanged(tmp_path):
    """无 parent_chunk_id 的结果不做替换。"""
    from faiss_store import FaissClient
    from kb_config import KB_COLLECTION

    client = FaissClient(str(tmp_path), default_dim=512)
    client.create_collection(KB_COLLECTION)

    retriever = HybridRetriever(use_rerank=False, llm=None)
    retriever._client = client

    results = [{"doc": {"id": "short_c000", "text": "短文档内容", "parent_chunk_id": None}, "rrf_score": 0.9}]
    expanded = retriever._expand_to_parents(results)
    assert expanded[0]["doc"]["text"] == "短文档内容"
```

- [ ] **Step 2: 运行测试，确认失败**

```bash
python -m pytest tests/test_rag_pipeline.py::test_expand_to_parents_replaces_text -v
```

预期：FAIL（`_expand_to_parents` 不存在）

- [ ] **Step 3: 在 `HybridRetriever` 中新增 `_expand_to_parents` 方法**

在 `_rerank` 方法之后、`search` 方法之前插入：

```python
    def _expand_to_parents(self, results: list[dict]) -> list[dict]:
        """
        命中子块 → 查 meta store 取父块文本替换，让 LLM 获得更完整的上下文。
        无 parent_chunk_id（短文档子块）的条目保持不变。
        """
        parent_ids = [
            r["doc"].get("parent_chunk_id")
            for r in results
            if r["doc"].get("parent_chunk_id")
        ]
        if not parent_ids:
            return results

        parents = self._client.get_by_ids(KB_COLLECTION, parent_ids)
        parent_map = {p["id"]: p for p in parents}

        expanded = []
        for result in results:
            parent_id = result["doc"].get("parent_chunk_id")
            if parent_id and parent_id in parent_map:
                result = dict(result)
                result["doc"] = dict(result["doc"])
                result["doc"]["text"] = parent_map[parent_id]["text"]
                result["doc"]["_expanded"] = True
            expanded.append(result)
        return expanded
```

- [ ] **Step 4: 在 `search` 方法末尾加父块扩展调用**

将 `search` 方法末尾的两行：

```python
        if self.use_rerank and fused:
            return self._rerank(query, fused, rerank_top_n)
        return fused[:rerank_top_n]
```

替换为：

```python
        if self.use_rerank and fused:
            results = self._rerank(query, fused, rerank_top_n)
        else:
            results = fused[:rerank_top_n]
        return self._expand_to_parents(results)
```

- [ ] **Step 5: 运行测试，确认通过**

```bash
python -m pytest tests/test_rag_pipeline.py -v
```

预期：全部 PASSED

- [ ] **Step 6: Commit**

```bash
git add rag_pipeline.py tests/test_rag_pipeline.py
git commit -m "feat: expand child chunk hits to parent chunks for richer generation context"
```

---

## Task 6: rebuild_kb 适配父子块

**Files:**
- Modify: `rebuild_kb.py`

- [ ] **Step 1: 修改 `rebuild_kb.py` 的 `build_chunks` 函数**

将：

```python
def build_chunks(documents: list[dict]) -> list[dict]:
    chunks: list[dict] = []
    for doc in documents:
        current = chunk_document(doc, chunk_size=150, overlap=30)
        chunks.extend(current)
        print(f"  {doc['id']} ({doc['title']}) -> {len(current)} chunks")
    return chunks
```

替换为：

```python
def build_chunks(documents: list[dict]) -> tuple[list[dict], list[dict]]:
    all_children: list[dict] = []
    all_parents:  list[dict] = []
    for doc in documents:
        children, parents = chunk_document(doc)
        all_children.extend(children)
        all_parents.extend(parents)
    return all_children, all_parents
```

- [ ] **Step 2: 修改 `main` 函数中的删除逻辑，清理父块 meta**

在 `main` 中找到：

```python
    if delete_ids:
        client.delete(KB_COLLECTION, ids=delete_ids)
        print(f"Deleted {len(delete_ids)} stale chunks")
```

替换为：

```python
    if delete_ids:
        client.delete(KB_COLLECTION, ids=delete_ids)
        print(f"Deleted {len(delete_ids)} stale chunks")

    # 清理已删除文档和变更文档的父块 meta
    doc_ids_to_clean = deleted_doc_ids | {doc["id"] for doc in changed_docs}
    if doc_ids_to_clean:
        client.delete_meta_by_doc_ids(KB_COLLECTION, doc_ids_to_clean)
        print(f"Cleaned parent meta for {len(doc_ids_to_clean)} doc(s)")
```

- [ ] **Step 3: 修改 `main` 函数中的插入逻辑，分开插入子块和父块**

将：

```python
    if docs_to_upsert:
        chunks = build_chunks(docs_to_upsert)
        print(f"\nEmbedding {len(chunks)} chunks...")
        vectors = embed([chunk["text"] for chunk in chunks])
        for chunk, vec in zip(chunks, vectors):
            chunk["vector"] = vec
        client.insert(KB_COLLECTION, chunks)
        print(f"Inserted {len(chunks)} chunks from {len(docs_to_upsert)} documents")
    else:
        print("No changed documents detected, skipping embeddings")
```

替换为：

```python
    if docs_to_upsert:
        child_chunks, parent_chunks = build_chunks(docs_to_upsert)
        print(f"\nEmbedding {len(child_chunks)} child chunks...")
        vectors = embed([chunk["text"] for chunk in child_chunks])
        for chunk, vec in zip(child_chunks, vectors):
            chunk["vector"] = vec
        client.insert(KB_COLLECTION, child_chunks)
        if parent_chunks:
            client.insert_meta(KB_COLLECTION, parent_chunks)
            print(f"Stored {len(parent_chunks)} parent chunks in meta store")
        print(f"Inserted {len(child_chunks)} child chunks from {len(docs_to_upsert)} documents")
    else:
        print("No changed documents detected, skipping embeddings")
```

- [ ] **Step 4: Commit**

```bash
git add rebuild_kb.py
git commit -m "feat: update rebuild_kb to insert parent/child chunks separately"
```

---

## Task 7: 重建知识库并运行评测对比

- [ ] **Step 1: 重建知识库**

```bash
cd E:\agent && python rebuild_kb.py
```

预期输出包含：
```
KB sync plan: X new, X changed, X unchanged, X deleted
Embedding X child chunks...
Stored X parent chunks in meta store
```

- [ ] **Step 2: 运行全量测试，确认无回归**

```bash
python -m pytest tests/ -v
```

预期：全部 PASSED

- [ ] **Step 3: 运行评测（20题）**

```bash
python evaluate.py --n 20 --seed 42
```

记录新指标，与基准对比：

| 指标 | 改前 | 改后目标 |
|------|------|---------|
| 检索覆盖度 (hit_score) | 0.820 | 0.90+ |
| 答案忠实度 (faithfulness) | 0.945 | ≥0.940 |
| 答案相关性 (relevance) | 0.890 | 0.93+ |
| 综合置信度 (confidence) | 0.761 | 0.85+ |
| 错误拒绝率 | 5.0% | <3% |

- [ ] **Step 4: 最终 commit**

```bash
git add .
git commit -m "feat: RAG improvement complete - jieba BM25 + query rewriting + parent-child chunks"
```
