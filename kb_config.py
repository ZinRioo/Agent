import os
from sentence_transformers import SentenceTransformer
from pymilvus import DataType, MilvusClient

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MILVUS_PATH = os.path.join(BASE_DIR, "milvus_db.db")
KB_COLLECTION = "company_docs"
MEM_COLLECTION = "user_memory"
EMBED_DIM = 512

_model: SentenceTransformer | None = None
_client: MilvusClient | None = None


def get_embed_model() -> SentenceTransformer:
    global _model
    if _model is None:
        _model = SentenceTransformer("BAAI/bge-small-zh-v1.5")
    return _model


def embed(texts: list[str]) -> list[list[float]]:
    return get_embed_model().encode(texts, normalize_embeddings=True).tolist()


def get_milvus_client() -> MilvusClient:
    global _client
    if _client is None:
        _client = MilvusClient(MILVUS_PATH)
    return _client


def _make_schema(client: MilvusClient) -> tuple:
    schema = client.create_schema(auto_id=False, enable_dynamic_field=True)
    schema.add_field("id", DataType.VARCHAR, is_primary=True, max_length=64)
    schema.add_field("vector", DataType.FLOAT_VECTOR, dim=EMBED_DIM)
    index_params = client.prepare_index_params()
    index_params.add_index("vector", metric_type="COSINE")
    return schema, index_params


def ensure_mem_collection(client: MilvusClient):
    if not client.has_collection(MEM_COLLECTION):
        schema, index_params = _make_schema(client)
        client.create_collection(MEM_COLLECTION, schema=schema, index_params=index_params)


def search_kb_milvus(client: MilvusClient, query: str, top_k: int = 3) -> tuple:
    if not client.has_collection(KB_COLLECTION):
        return [], "知识库未初始化，请先运行 rebuild_kb.py"

    vec = embed([query])[0]
    results = client.search(
        KB_COLLECTION,
        [vec],
        limit=top_k,
        output_fields=["text", "topic"],
    )

    hits = results[0] if results else []
    if not hits:
        return [], "未找到相关文档"

    docs_str = "\n\n".join(
        f"【{h['entity'].get('topic', '未知')}】\n{h['entity'].get('text', '')}"
        for h in hits
    )
    return hits, docs_str
