"""
向量库公共配置（Milvus Lite 版）
所有模块统一引用此文件
"""
import os
from pymilvus import MilvusClient, DataType
from sentence_transformers import SentenceTransformer

BASE_DIR    = os.path.dirname(os.path.abspath(__file__))
MILVUS_PATH = os.path.join(BASE_DIR, "milvus_db.db")
KB_COLLECTION  = "company_docs"
MEM_COLLECTION = "user_memory"
EMBED_DIM = 512   # BAAI/bge-small-zh-v1.5 输出维度

_model: SentenceTransformer = None
_client: MilvusClient = None


def get_embed_model() -> SentenceTransformer:
    """单例：BGE 模型只加载一次"""
    global _model
    if _model is None:
        _model = SentenceTransformer("BAAI/bge-small-zh-v1.5")
    return _model


def embed(texts: list) -> list:
    """文本 → 归一化向量列表（适合 cosine 检索）"""
    return get_embed_model().encode(texts, normalize_embeddings=True).tolist()


def get_milvus_client() -> MilvusClient:
    """单例：Milvus Lite 客户端"""
    global _client
    if _client is None:
        _client = MilvusClient(MILVUS_PATH)
    return _client


def _make_schema(client: MilvusClient) -> tuple:
    """返回 (schema, index_params)，带动态字段（text/topic/created_at 等无需提前声明）"""
    schema = client.create_schema(auto_id=False, enable_dynamic_field=True)
    schema.add_field("id", DataType.VARCHAR, is_primary=True, max_length=64)
    schema.add_field("vector", DataType.FLOAT_VECTOR, dim=EMBED_DIM)

    index_params = client.prepare_index_params()
    index_params.add_index("vector", metric_type="COSINE")
    return schema, index_params


def ensure_mem_collection(client: MilvusClient):
    """若 user_memory 不存在则创建"""
    if not client.has_collection(MEM_COLLECTION):
        schema, index_params = _make_schema(client)
        client.create_collection(MEM_COLLECTION, schema=schema, index_params=index_params)


# ── 向后兼容：给 evaluate.py 等模块直接用 ────────────────
def search_kb_milvus(client: MilvusClient, query: str, top_k: int = 3) -> tuple:
    """
    返回 (hits, docs_str)
    hits: [{"id": ..., "distance": ..., "entity": {"text": ..., "topic": ...}}]
    docs_str: 拼接好的上下文字符串
    """
    if not client.has_collection(KB_COLLECTION):
        return [], "知识库未初始化，请先运行 rebuild_kb.py"
    vec = embed([query])[0]
    results = client.search(
        KB_COLLECTION, [vec],
        limit=top_k,
        output_fields=["text", "topic"]
    )
    hits = results[0] if results else []
    if not hits:
        return [], "未找到相关文档"
    docs_str = "\n\n".join([
        f"【{h['entity']['topic']}】\n{h['entity']['text']}"
        for h in hits
    ])
    return hits, docs_str
