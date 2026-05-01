"""
RAG 优化流水线（四个模块）

1. 索引优化   : 滑动窗口文档分块，保留块间上下文连续性
2. 检索优化   : BM25关键词检索 + 向量检索 → RRF融合 → Cross-Encoder重排序
3. 生成优化   : LLM上下文压缩 + 答案引用溯源（[1][2]标注）
4. 评估体系   : 检索召回率 / 检索精确率 / 答案忠实度 / 答案相关性（RAGAS四维）
"""
from __future__ import annotations

import re
import json
import math
import jieba
from openai import OpenAI
from kb_config import get_db_client, embed, KB_COLLECTION


# ═══════════════════════════════════════════════════════════════════════════════
# 1. 索引优化：自适应双层分块（父子块）
# ═══════════════════════════════════════════════════════════════════════════════

def _split_text(text: str, chunk_size: int, overlap: int) -> list[str]:
    """滑动窗口切分文本，在标点自然边界截断。"""
    pieces: list[str] = []
    start = 0
    while start < len(text):
        end = start + chunk_size
        piece = text[start:end]
        if end < len(text):
            for sep in ("。", "；", "，"):
                pos = piece.rfind(sep)
                if pos > chunk_size // 2:
                    piece = piece[: pos + 1]
                    break
        pieces.append(piece)
        if end >= len(text):
            break   # 已到末尾，避免 overlap 导致的微小尾块死循环
        start += max(len(piece) - overlap, 1)
    return pieces


def chunk_document(doc: dict) -> tuple[list[dict], list[dict]]:
    """
    自适应双层分块策略：

    - 短文档（原始文本 ≤ 300 字）：整条作为一个子块，不切分，无父块
    - 长文档（> 300 字）：先切父块（400 字，overlap=50），
      再把父块切子块（150 字，overlap=20）

    检索用子块（精度高），生成用父块（上下文完整）。
    子块含 parent_chunk_id 字段；父块仅存文本，不参与向量检索。

    返回：(child_chunks, parent_chunks)
        child_chunks  — 带 vector 字段槽的列表，可直接 embed 后插入知识库
        parent_chunks — 无 vector，通过 insert_parents 存入侧表
    """
    text = doc["text"]
    meta = {k: doc.get(k, "") for k in (
        "content_hash", "topic", "category", "title", "source_type", "source_path"
    )}

    if len(text) <= 300:
        return [{
            "id":              f"{doc['id']}_c000",
            "doc_id":          doc["id"],
            "chunk_index":     0,
            "parent_chunk_id": "",
            "text":            text,
            **meta,
        }], []

    # 长文档：父块 → 子块
    parent_texts = _split_text(text, chunk_size=400, overlap=50)
    parent_chunks: list[dict] = []
    child_chunks:  list[dict] = []
    child_idx = 0

    for p_idx, p_text in enumerate(parent_texts):
        parent_id = f"{doc['id']}_p{p_idx:03d}"
        parent_chunks.append({
            "id":     parent_id,
            "doc_id": doc["id"],
            "text":   p_text,
            **meta,
        })
        for c_text in _split_text(p_text, chunk_size=150, overlap=20):
            child_chunks.append({
                "id":              f"{doc['id']}_c{child_idx:03d}",
                "doc_id":          doc["id"],
                "chunk_index":     child_idx,
                "parent_chunk_id": parent_id,
                "text":            c_text,
                **meta,
            })
            child_idx += 1

    return child_chunks, parent_chunks


# ═══════════════════════════════════════════════════════════════════════════════
# 2. 检索优化：BM25 + 混合检索 + Cross-Encoder Rerank
# ═══════════════════════════════════════════════════════════════════════════════

class _BM25:
    """
    纯 Python Okapi BM25，jieba 词级分词，专为中文短文本优化。
    k1=1.5, b=0.75（标准默认值）
    """

    def __init__(self, corpus: list[str]):
        self.k1 = 1.5
        self.b  = 0.75
        self._tok: list[list[str]] = [jieba.lcut(t) for t in corpus]
        self._N   = len(corpus)
        dl        = [len(t) for t in self._tok]
        self._dl  = dl
        self._avg = sum(dl) / max(self._N, 1)
        self._idf = self._build_idf()

    def _build_idf(self) -> dict[str, float]:
        df: dict[str, int] = {}
        for tokens in self._tok:
            for ch in set(tokens):
                df[ch] = df.get(ch, 0) + 1
        return {
            term: math.log((self._N - freq + 0.5) / (freq + 0.5) + 1)
            for term, freq in df.items()
        }

    def score(self, query: str) -> list[float]:
        """返回 query 对语料中每个文档的 BM25 分值（与语料等长列表）。"""
        q_tokens = jieba.lcut(query)
        scores   = []
        for i, tokens in enumerate(self._tok):
            tf_map: dict[str, int] = {}
            for ch in tokens:
                tf_map[ch] = tf_map.get(ch, 0) + 1
            s = 0.0
            ratio = self._dl[i] / max(self._avg, 1)
            for term in set(q_tokens):
                if term not in self._idf:
                    continue
                tf  = tf_map.get(term, 0)
                num = tf * (self.k1 + 1)
                den = tf + self.k1 * (1 - self.b + self.b * ratio)
                s  += self._idf[term] * num / max(den, 1e-9)
            scores.append(s)
        return scores


# 全局 Cross-Encoder 单例缓存
_reranker_cache: dict = {}


def _get_reranker(model_name: str = "BAAI/bge-reranker-base"):
    """懒加载 Cross-Encoder，进程内单例，避免重复加载 ~270MB 权重。"""
    if model_name not in _reranker_cache:
        from sentence_transformers import CrossEncoder
        _reranker_cache[model_name] = CrossEncoder(model_name)
    return _reranker_cache[model_name]


class HybridRetriever:
    """
    混合检索器：向量检索（BGE密集向量）+ BM25（稀疏关键词）→ RRF融合 → Rerank精排

    参数：
        alpha         : 向量检索的 RRF 权重（BM25 权重为 1-alpha），默认 0.7
        use_rerank    : 是否启用 Cross-Encoder 重排序，默认 True
        reranker_model: Reranker 模型名，默认 "BAAI/bge-reranker-base"
    """

    def __init__(
        self,
        alpha: float = 0.7,
        use_rerank: bool = True,
        reranker_model: str = "BAAI/bge-reranker-base",
        llm: OpenAI | None = None,
    ):
        self.alpha          = alpha
        self.use_rerank     = use_rerank
        self.reranker_model = reranker_model
        self._client        = get_db_client()
        self._llm           = llm
        self._docs_cache: list[dict] | None = None

    # ── 全量文档缓存（BM25 用）──────────────────────────────────

    def _all_docs(self) -> list[dict]:
        """加载全量文档，首次调用后缓存；知识库重建后需调用 reset_cache()。"""
        if self._docs_cache is None:
            self._docs_cache = self._client.query(
                KB_COLLECTION,
                filter='id != ""',
                output_fields=[
                    "id", "text", "topic", "category", "doc_id", "chunk_index",
                    "parent_chunk_id", "title", "source_type", "source_path",
                ],
            )
        return self._docs_cache

    def reset_cache(self):
        """知识库重建后调用，清除 BM25 文档缓存。"""
        self._docs_cache = None

    # ── Query Rewriting ───────────────────────────────────────────

    def _rewrite_query(self, query: str) -> list[str]:
        """用 LLM 把问句改写为 2-3 个检索关键词串，失败时返回空列表。"""
        if self._llm is None:
            return []
        try:
            resp = self._llm.chat.completions.create(
                model="deepseek-chat",
                messages=[
                    {
                        "role": "system",
                        "content": (
                            "你是检索关键词生成器。将用户问题改写为2-3个简短的检索关键词串，"
                            "每行一个，只输出关键词串，不要解释。\n"
                            "示例：\n输入：员工能请几天年假？\n输出：\n年假天数\n员工假期规定\n带薪休假政策"
                        ),
                    },
                    {"role": "user", "content": query},
                ],
                max_tokens=30,
                temperature=0.0,
            )
            text = resp.choices[0].message.content.strip()
            return [line.strip() for line in text.splitlines() if line.strip()]
        except Exception:
            return []

    # ── 单路检索 ─────────────────────────────────────────────────

    def _vector_search(self, query: str, top_k: int) -> list[dict]:
        vec  = embed([query])[0]
        hits = self._client.search(
            KB_COLLECTION,
            [vec],
            limit=top_k,
            output_fields=[
                "id", "text", "topic", "category", "doc_id", "chunk_index",
                "title", "source_type", "source_path",
            ],
        )[0]
        return [{"doc": h["entity"], "vec_score": float(h["distance"])} for h in hits]

    def _bm25_search(self, query: str, top_k: int) -> list[dict]:
        docs = self._all_docs()
        if not docs:
            return []
        bm25   = _BM25([d["text"] for d in docs])
        scores = bm25.score(query)
        ranked = sorted(enumerate(scores), key=lambda x: x[1], reverse=True)
        return [
            {"doc": docs[i], "bm25_score": float(s)}
            for i, s in ranked[:top_k]
            if s > 0
        ]

    # ── RRF 融合 ──────────────────────────────────────────────────

    def _rrf_fuse(
        self,
        vec_results: list[dict],
        bm25_results: list[dict],
        k: int = 60,
    ) -> list[dict]:
        """
        Reciprocal Rank Fusion：
        score(d) = alpha / (k + rank_vec) + (1-alpha) / (k + rank_bm25)
        """
        rrf: dict[str, float] = {}
        doc_map: dict[str, dict] = {}

        for rank, item in enumerate(vec_results):
            did = item["doc"]["id"]
            rrf[did] = rrf.get(did, 0.0) + self.alpha / (k + rank + 1)
            doc_map[did] = item["doc"]

        for rank, item in enumerate(bm25_results):
            did = item["doc"]["id"]
            rrf[did] = rrf.get(did, 0.0) + (1 - self.alpha) / (k + rank + 1)
            doc_map[did] = item["doc"]

        return [
            {"doc": doc_map[did], "rrf_score": rrf[did]}
            for did in sorted(rrf, key=lambda x: rrf[x], reverse=True)
        ]

    # ── 父块上下文补全 ────────────────────────────────────────────

    def _enrich_with_parent(self, results: list[dict]) -> list[dict]:
        """命中子块后，用父块文本替换 doc['text']，为生成阶段提供完整上下文。"""
        parent_ids = [
            r["doc"]["parent_chunk_id"]
            for r in results
            if r["doc"].get("parent_chunk_id")
        ]
        if not parent_ids:
            return results
        parents = self._client.get_parents(KB_COLLECTION, parent_ids)
        for r in results:
            pid = r["doc"].get("parent_chunk_id")
            if pid and pid in parents:
                r["doc"]["text"] = parents[pid]["text"]
        return results

    # ── Cross-Encoder 重排序 ──────────────────────────────────────

    def _rerank(self, query: str, candidates: list[dict], top_n: int) -> list[dict]:
        if not candidates:
            return []
        reranker = _get_reranker(self.reranker_model)
        pairs    = [(query, c["doc"]["text"]) for c in candidates]
        scores   = reranker.predict(pairs)
        for c, s in zip(candidates, scores):
            c["rerank_score"] = float(s)
        candidates.sort(key=lambda x: x["rerank_score"], reverse=True)
        return candidates[:top_n]

    # ── 公开接口 ──────────────────────────────────────────────────

    def search(self, query: str, top_k: int = 5, rerank_top_n: int = 3) -> list[dict]:
        """
        完整混合检索流程：

          向量检索(top_k) ─┐
                           ├─ RRF融合 → Cross-Encoder重排 → top_n
          BM25检索(top_k)  ─┘

        返回：[{"doc": {id, text, topic, doc_id, chunk_index, ...},
                "rrf_score": float,
                "rerank_score": float（use_rerank=True 时）}, ...]
        """
        if not self._client.has_collection(KB_COLLECTION):
            return []

        # Query rewriting：原始 query + 改写关键词串，取并集后 RRF 融合
        all_queries = [query] + self._rewrite_query(query)

        seen_vec:  set[str] = set()
        seen_bm25: set[str] = set()
        merged_vec:  list[dict] = []
        merged_bm25: list[dict] = []
        for q in all_queries:
            for item in self._vector_search(q, top_k):
                did = item["doc"]["id"]
                if did not in seen_vec:
                    seen_vec.add(did)
                    merged_vec.append(item)
            for item in self._bm25_search(q, top_k):
                did = item["doc"]["id"]
                if did not in seen_bm25:
                    seen_bm25.add(did)
                    merged_bm25.append(item)

        fused = self._rrf_fuse(merged_vec, merged_bm25)

        if self.use_rerank and fused:
            ranked = self._rerank(query, fused, rerank_top_n)
        else:
            ranked = fused[:rerank_top_n]
        return self._enrich_with_parent(ranked)


# ═══════════════════════════════════════════════════════════════════════════════
# 3. 生成优化：上下文压缩 + 引用溯源
# ═══════════════════════════════════════════════════════════════════════════════

def compress_context(
    llm: OpenAI,
    query: str,
    docs: list[dict],
) -> tuple[str, list[dict]]:
    """
    上下文压缩：让 LLM 从检索文档中提取与问题相关的句子，
    丢弃无关内容，减少后续生成的输入 token 数。

    每个片段用 [N] 编号，生成时引用对应编号实现溯源。

    返回：
        compressed_str : 压缩后的上下文字符串（含 [N] 编号）
        sources        : [{"ref": "[1]", "doc_id": ..., "topic": ..., "snippet": ...}, ...]
    """
    if not docs:
        return "", []

    # 构建带编号的原始上下文，交给 LLM 压缩
    numbered = "\n\n".join(
        f"[{i}]【{d['doc'].get('topic', '')}】\n{d['doc']['text']}"
        for i, d in enumerate(docs, 1)
    )

    resp = llm.chat.completions.create(
        model="deepseek-chat",
        messages=[
            {
                "role": "system",
                "content": (
                    "从以下编号文档中，提取与问题直接相关的句子。\n"
                    "每条提取的信息前保留原有的 [N] 编号，多条信息可引用同一编号。\n"
                    "完全不相关的文档直接忽略，不要输出。\n"
                    "只输出提取结果，不要解释或添加额外内容。"
                ),
            },
            {"role": "user", "content": f"问题：{query}\n\n文档：\n{numbered}"},
        ],
        max_tokens=400,
    )

    compressed = resp.choices[0].message.content.strip()

    # 从压缩结果中提取被引用的编号
    cited_indices = sorted({int(m) for m in re.findall(r"\[(\d+)\]", compressed)})
    sources = [
        {
            "ref":         f"[{idx}]",
            "doc_id":      docs[idx - 1]["doc"].get("doc_id", docs[idx - 1]["doc"]["id"]),
            "topic":       docs[idx - 1]["doc"].get("topic", ""),
            "title":       docs[idx - 1]["doc"].get("title", ""),
            "source_type": docs[idx - 1]["doc"].get("source_type", ""),
            "source_path": docs[idx - 1]["doc"].get("source_path", ""),
            "snippet":     docs[idx - 1]["doc"]["text"][:80],
        }
        for idx in cited_indices
        if 1 <= idx <= len(docs)
    ]

    # 降级：若 LLM 未输出任何引用，保留全量上下文
    if not sources:
        compressed = numbered
        sources = [
            {
                "ref":         f"[{i}]",
                "doc_id":      d["doc"].get("doc_id", d["doc"]["id"]),
                "topic":       d["doc"].get("topic", ""),
                "title":       d["doc"].get("title", ""),
                "source_type": d["doc"].get("source_type", ""),
                "source_path": d["doc"].get("source_path", ""),
                "snippet":     d["doc"]["text"][:80],
            }
            for i, d in enumerate(docs, 1)
        ]

    return compressed, sources


def build_cited_prompt(query: str, compressed_ctx: str) -> list[dict]:
    """
    构建带引用指令的 messages，供 LLM 生成带 [N] 溯源标注的答案。
    可直接传入 openai.chat.completions.create(messages=...) 使用。
    """
    return [
        {
            "role": "system",
            "content": (
                "你是公司内部助手，只根据以下压缩文档回答问题。\n"
                "引用文档内容时，在句尾标注对应的 [N] 编号（如：住宿上限为500元[1]）。\n"
                "如果文档中没有答案，明确说'文档中未找到相关信息'，不要编造内容。\n\n"
                f"【压缩文档】\n{compressed_ctx}"
            ),
        },
        {"role": "user", "content": query},
    ]


# ═══════════════════════════════════════════════════════════════════════════════
# 4. 评估体系（RAGAS 四维）
# ═══════════════════════════════════════════════════════════════════════════════

class RAGEvaluator:
    """
    RAGAS 启发的四维 RAG 评估体系：

    ① 检索召回率  (Retrieval Recall)    : |命中相关文档| / |全部相关文档|
    ② 检索精确率  (Retrieval Precision) : |命中相关文档| / |检索返回文档数|
    ③ 答案忠实度  (Answer Faithfulness) : 答案声明是否全部来自检索文档（无幻觉）
    ④ 答案相关性  (Answer Relevance)    : 答案是否真正回答了问题

    ①② 基于集合运算（精确、无 LLM 开销）
    ③④ 基于 LLM 语义判断（每题各 1 次 LLM 调用）
    """

    def __init__(self, llm: OpenAI):
        self.llm = llm

    # ── ① 检索召回率 ──────────────────────────────────────────────

    @staticmethod
    def retrieval_recall(
        retrieved_doc_ids: list[str],
        relevant_doc_ids: list[str],
    ) -> float:
        """召回率 = |命中相关文档| / |全部相关文档|"""
        if not relevant_doc_ids:
            return 1.0
        hit = len(set(retrieved_doc_ids) & set(relevant_doc_ids))
        return round(hit / len(set(relevant_doc_ids)), 4)

    # ── ② 检索精确率 ──────────────────────────────────────────────

    @staticmethod
    def retrieval_precision(
        retrieved_doc_ids: list[str],
        relevant_doc_ids: list[str],
    ) -> float:
        """精确率 = |命中相关文档| / |检索返回文档数|"""
        if not retrieved_doc_ids:
            return 0.0
        hit = len(set(retrieved_doc_ids) & set(relevant_doc_ids))
        return round(hit / len(set(retrieved_doc_ids)), 4)

    # ── ③ 答案忠实度 ──────────────────────────────────────────────

    def answer_faithfulness(self, answer: str, context_docs: list[dict]) -> dict:
        """
        忠实度：答案中的每条原子性陈述是否能在检索文档中找到依据。
        LLM 单次批量判断所有声明，返回忠实度分数及幻觉内容列表。

        返回：{"score": 0~1, "faithful_claims": int, "total_claims": int,
               "unfaithful": ["幻觉内容..."]}
        """
        context = "\n".join(
            d["doc"].get("text", "") for d in context_docs
        )
        resp = self.llm.chat.completions.create(
            model="deepseek-chat",
            messages=[
                {
                    "role": "system",
                    "content": (
                        "评估答案的忠实度：答案中的陈述是否全部来自给定文档，不含编造内容。\n"
                        "步骤：\n"
                        "  1. 将答案拆解为若干独立的原子性陈述\n"
                        "  2. 对每条陈述，判断给定文档中是否有明确依据\n"
                        "只返回 JSON（不要加```）：\n"
                        '{"faithful_claims": 有文档支持的陈述数, '
                        '"total_claims": 总陈述数, '
                        '"score": 忠实度小数0到1, '
                        '"unfaithful": ["无文档依据的陈述..."]}'
                    ),
                },
                {
                    "role": "user",
                    "content": f"【文档】\n{context}\n\n【答案】\n{answer}",
                },
            ],
        )
        try:
            r = json.loads(resp.choices[0].message.content)
            return {
                "score":           round(float(r.get("score", 0)), 4),
                "faithful_claims": int(r.get("faithful_claims", 0)),
                "total_claims":    int(r.get("total_claims", 0)),
                "unfaithful":      r.get("unfaithful", []),
            }
        except Exception:
            return {"score": 0.5, "faithful_claims": 0, "total_claims": 0, "unfaithful": []}

    # ── ④ 答案相关性 ──────────────────────────────────────────────

    def answer_relevance(self, question: str, answer: str) -> dict:
        """
        相关性：答案是否直接、完整地回答了问题（与检索内容无关，只看问答对）。
        1.0=完全回答，0.5~0.9=部分回答，0~0.4=未回答或明显偏题。

        返回：{"score": 0~1, "reason": str}
        """
        resp = self.llm.chat.completions.create(
            model="deepseek-chat",
            messages=[
                {
                    "role": "system",
                    "content": (
                        "评估答案与问题的相关性（答案是否直接、完整地回答了问题）。\n"
                        "评分：1.0=完全回答；0.5~0.9=部分回答；0~0.4=未回答或偏题。\n"
                        "只返回 JSON（不要加```）：\n"
                        '{"score": 0到1的小数, "reason": "一句话说明"}'
                    ),
                },
                {
                    "role": "user",
                    "content": f"问题：{question}\n\n答案：{answer}",
                },
            ],
        )
        try:
            r = json.loads(resp.choices[0].message.content)
            return {
                "score":  round(float(r.get("score", 0)), 4),
                "reason": r.get("reason", ""),
            }
        except Exception:
            return {"score": 0.5, "reason": "解析失败"}

    # ── 单题全维度评估 ──────────────────────────────────────────────

    def evaluate_one(
        self,
        item: dict,
        retrieved_docs: list[dict],
        answer: str,
    ) -> dict:
        """
        对单题进行四维评估。

        参数：
            item           : {"id", "question", "relevant_doc_ids": ["doc1", ...], ...}
            retrieved_docs : HybridRetriever.search() 的返回值
            answer         : 最终生成的答案文本
        """
        # 从 chunk_id 中提取父 doc_id（兼容 "doc3_c000" 和 "doc3" 两种格式）
        retrieved_doc_ids = list({
            d["doc"].get("doc_id", d["doc"]["id"].split("_c")[0])
            for d in retrieved_docs
        })
        relevant_doc_ids = item.get("relevant_doc_ids", [])

        recall    = self.retrieval_recall(retrieved_doc_ids, relevant_doc_ids)
        precision = self.retrieval_precision(retrieved_doc_ids, relevant_doc_ids)
        faith     = self.answer_faithfulness(answer, retrieved_docs)
        relevance = self.answer_relevance(item["question"], answer)

        return {
            "id":                  item["id"],
            "question":            item["question"],
            "answer":              answer[:300],
            "retrieved_doc_ids":   retrieved_doc_ids,
            "relevant_doc_ids":    relevant_doc_ids,
            # 四维指标
            "retrieval_recall":    recall,
            "retrieval_precision": precision,
            "answer_faithfulness": faith["score"],
            "faithfulness_detail": faith,
            "answer_relevance":    relevance["score"],
            "relevance_detail":    relevance,
        }

    # ── 批量评估入口 ──────────────────────────────────────────────

    def evaluate_dataset(
        self,
        dataset: list[dict],
        retriever: HybridRetriever,
        llm: OpenAI,
    ) -> dict:
        """
        在完整评测集上运行四维评估，返回各指标平均分和逐题明细。

        评测流程（每题）：
          1. HybridRetriever.search()  → 混合检索 + 重排序
          2. compress_context()        → 上下文压缩
          3. 非流式 LLM 生成答案        → answer
          4. evaluate_one()            → 四维打分
        """
        results = []
        for item in dataset:
            docs = retriever.search(item["question"], top_k=5, rerank_top_n=3)
            if not docs:
                continue

            # 上下文压缩
            compressed_ctx, _ = compress_context(llm, item["question"], docs)
            if not compressed_ctx:
                compressed_ctx = "\n".join(d["doc"]["text"] for d in docs)

            # 非流式生成（评测场景）
            messages = build_cited_prompt(item["question"], compressed_ctx)
            resp = llm.chat.completions.create(
                model="deepseek-chat",
                messages=messages,
            )
            answer = resp.choices[0].message.content

            result = self.evaluate_one(item, docs, answer)
            results.append(result)
            print(
                f"  [{item['id']}] "
                f"召回:{result['retrieval_recall']:.2f}  "
                f"精确:{result['retrieval_precision']:.2f}  "
                f"忠实:{result['answer_faithfulness']:.2f}  "
                f"相关:{result['answer_relevance']:.2f}"
            )

        if not results:
            return {}

        def avg(key: str) -> float:
            return round(sum(r[key] for r in results) / len(results), 4)

        return {
            "total":               len(results),
            "retrieval_recall":    avg("retrieval_recall"),
            "retrieval_precision": avg("retrieval_precision"),
            "answer_faithfulness": avg("answer_faithfulness"),
            "answer_relevance":    avg("answer_relevance"),
            "details":             results,
        }
