import os
import re
os.environ.setdefault("HF_HUB_OFFLINE", "1")  # 优先使用本地缓存，不联网检查更新
from sentence_transformers import SentenceTransformer
from chroma_store import ChromaClient

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
CHROMA_DB_PATH = os.path.join(BASE_DIR, "chroma_db")
KB_COLLECTION = "company_docs"
EMBED_DIM = 512

_model: SentenceTransformer | None = None
_client: ChromaClient | None = None


def get_embed_model() -> SentenceTransformer:
    global _model
    if _model is None:
        _model = SentenceTransformer("BAAI/bge-small-zh-v1.5")
    return _model


def embed(texts: list[str]) -> list[list[float]]:
    return get_embed_model().encode(texts, normalize_embeddings=True).tolist()


def get_db_client() -> ChromaClient:
    global _client
    if _client is None:
        _client = ChromaClient(CHROMA_DB_PATH, default_dim=EMBED_DIM)
    return _client


def _make_schema(client) -> tuple:
    """兼容 rebuild_kb.py 的调用，ChromaDB 不需要 schema，返回占位值。"""
    return None, None


def get_mem_collection(user_id: str) -> str:
    """返回用户专属 memory collection 名称，如 mem_alice。"""
    if not re.match(r'^[a-zA-Z0-9_-]+$', user_id):
        raise ValueError(f"user_id 只允许字母、数字、下划线和连字符，收到：{user_id!r}")
    return f"mem_{user_id}"


def ensure_mem_collection(client: ChromaClient, user_id: str) -> None:
    """如果用户的 memory collection 不存在则创建。"""
    col = get_mem_collection(user_id)
    if not client.has_collection(col):
        client.create_collection(col)


def get_user_profile(client: ChromaClient, user_id: str) -> str:
    """读取用户结构化画像文本，不存在时返回空字符串。"""
    ensure_mem_collection(client, user_id)
    col = get_mem_collection(user_id)
    profile_id = f"profile_{user_id}"
    rows = client.query(col, output_fields=["id", "text"])
    for r in rows:
        if r.get("id") == profile_id:
            return r.get("text", "")
    return ""


def save_user_profile(client: ChromaClient, user_id: str, profile_text: str) -> None:
    """覆盖写入用户画像（upsert），created_at 标记为 'profile' 便于过滤。"""
    ensure_mem_collection(client, user_id)
    col = get_mem_collection(user_id)
    vec = embed([profile_text])[0]
    client.insert(col, [{
        "id": f"profile_{user_id}",
        "vector": vec,
        "text": profile_text,
        "created_at": "profile",
    }])


def search_kb(client: ChromaClient, query: str, top_k: int = 3) -> tuple:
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
