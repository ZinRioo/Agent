# RAG 效果提升设计文档

**日期**：2026-04-21
**目标**：提升检索覆盖度（hit_score）和答案相关性（relevance），进而提升综合置信度（confidence）

## 背景

当前评测基准：

| 指标 | 当前值 | 目标值 |
|------|--------|--------|
| 检索覆盖度 (hit_score) | 0.820 | 0.90+ |
| 答案忠实度 (faithfulness) | 0.945 | 保持 |
| 答案相关性 (relevance) | 0.890 | 0.93+ |
| 综合置信度 (confidence) | 0.761 | 0.85+ |
| 错误拒绝率 | 5.0% | <3% |

主要短板是 hit_score，原因：
1. BM25 字符级分词对中文词义捕获不足
2. 用户口语化问句与文档表达存在语义 gap
3. chunk_size=150 对长文档切割过碎，上下文断裂

知识库为**混合型**（长文档 + 短 FAQ 并存）。

## 不改动范围

SSE 协议、前端静态文件、auth 模块、evaluate.py、skills 系统、REACT_SYSTEM_PROMPT。

---

## 改动一：jieba 词级 BM25

### 问题
`_BM25` 使用 `list(text)` 字符级分词，"年假政策" 被拆为 ["年","假","政","策"]，词义信息丢失，关键词检索精度低。

### 方案
引入 `jieba.lcut()` 做词级分词。检索和索引使用同一分词器，保持一致性。

### 改动文件
`rag_pipeline.py` — `_BM25.__init__` 和 `_BM25.score`

```python
# 改前
self._tok = [list(t) for t in corpus]
# ...
q_tokens = list(query)

# 改后
import jieba
self._tok = [jieba.lcut(t) for t in corpus]
# ...
q_tokens = jieba.lcut(query)
```

### 依赖
`pip install jieba`（无需额外模型，纯 Python）

---

## 改动二：Query Rewriting

### 问题
用户问句口语化（"员工能请几天年假"），文档表达书面化（"年假天数规定"），直接检索存在语义 gap，导致向量检索和 BM25 都未能命中。

### 方案
在 `HybridRetriever.search` 入口新增一次轻量 LLM 调用，将问句改写为 2-3 个检索友好的关键词串。

**改写策略**：
- 改写结果与原始 query **都**参与检索，取并集后送入 RRF 融合，防止改写失误丢失原始语义
- `max_tokens=30`，延迟影响约 150-200ms
- `HybridRetriever` 新增参数 `use_query_rewrite: bool = True`，支持关闭

**示例**：
```
输入：员工能请几天年假？
输出：年假天数 员工假期规定 带薪休假政策
```

### 改动文件
`rag_pipeline.py` — `HybridRetriever.__init__`、新增 `_rewrite_query()` 方法、`search()` 入口

### 数据流
```
用户问题
  ├─ 原始 query ──────────────────────────────┐
  └─ LLM改写 → 改写query                      │
       ├─ 向量检索(改写query, top_k)            ├─ RRF融合 → Rerank → top_n
       ├─ BM25检索(改写query, top_k)           │
       ├─ 向量检索(原始query, top_k) ──────────┘
       └─ BM25检索(原始query, top_k)
```

---

## 改动三：父子块索引

### 问题
`chunk_size=150` 对长文档（>1000 字）切割过碎，导致：
1. 单块语义不完整，向量相似度偏低，检索命中率下降
2. 即使命中，LLM 拿到的上下文太短，答案覆盖不全

短 FAQ 文档（<300 字）不需要切块，强行切块反而降低信息密度。

### 方案
两级分块策略：

| 文档类型 | 策略 |
|---------|------|
| 短文档（原文 ≤ 300 字） | 整条入库，不切块 |
| 长文档（原文 > 300 字） | 先切父块（400字，overlap=50），再切子块（150字，overlap=20） |

**检索用子块**（语义集中，向量精度高），**生成用父块**（上下文完整，覆盖度高）。

### 数据结构变化
子块新增字段 `parent_chunk_id: str`，指向所属父块 ID。
父块存储于同一 collection，字段 `is_parent: bool = True`，不参与向量检索（不写入 FAISS index）。

### 查询时行为
1. 向量检索 + BM25 只在子块中搜索
2. 命中子块后，按 `parent_chunk_id` 查询父块文本
3. 将父块文本送入 LLM（而非子块文本）

### 改动文件
- `rag_pipeline.py` — `chunk_document()` 重构为自适应双层分块
- `faiss_store.py` — `insert` / `search` 支持过滤 `is_parent=True` 的块不入索引；新增 `get_by_ids()` 支持按 parent_chunk_id 批量查父块
- `rebuild_kb.py` — `build_chunks()` 适配新返回结构（子块列表 + 父块列表分开插入）

### 重建要求
改动后需执行一次 `python rebuild_kb.py` 重建知识库。

---

## 实施顺序

三项改动相互正交，建议按以下顺序落地，每步后运行 `evaluate.py` 验证收益：

1. **jieba BM25**（改动最小，无需重建知识库，预期 hit_score +0.02~0.04）
2. **Query Rewriting**（无需重建知识库，预期 hit_score +0.04~0.06，refuse_rate 下降）
3. **父子块**（需重建知识库，预期 hit_score +0.03~0.05，relevance 同步提升）

---

## 风险与缓解

| 风险 | 缓解措施 |
|------|---------|
| jieba 分词对专业术语切词不准 | 可在 `jieba.load_userdict()` 加载领域词典 |
| Query Rewriting 增加延迟 | `use_query_rewrite=False` 可快速关闭；evaluate 时分别测对比 |
| 父子块重建耗时 | 仅影响重建阶段，线上服务不受影响 |
| 父子块存储增加约 2x | FAISS 本地存储，可接受 |
