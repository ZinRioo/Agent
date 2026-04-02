"""
重建知识库（Milvus Lite 版）
运行一次即可：python rebuild_kb.py

优化：使用滑动窗口分块（chunk_size=150, overlap=30），
      每个文档拆成多个 chunk，并存储 doc_id / chunk_index 便于溯源。
"""
from kb_config import (
    get_milvus_client, embed, _make_schema,
    KB_COLLECTION, EMBED_DIM
)
from rag_pipeline import chunk_document

DOCUMENTS = [
    {
        "id": "doc1",
        "text": "公司报销流程：员工出差需提前填写出差申请单，经部门主管审批后方可出发。"
                "报销时需提供发票原件、出差申请单及行程单。差旅费报销标准："
                "国内出差住宿费不超过500元/天，餐费不超过100元/天。",
        "topic": "报销",
        "category": "HR"
    },
    {
        "id": "doc2",
        "text": "年假政策：员工工作满1年享有5天年假，满3年享有10天年假，满10年享有15天年假。"
                "年假需提前3天申请，经主管批准后方可休假。未使用的年假可在次年3月前补休。",
        "topic": "假期",
        "category": "HR"
    },
    {
        "id": "doc3",
        "text": "技术栈规范：后端服务统一使用 Python 3.10+ 或 Go 1.21+。"
                "数据库主库使用 PostgreSQL，缓存使用 Redis。"
                "所有 API 必须遵循 RESTful 规范，并提供 OpenAPI 文档。"
                "代码必须通过单元测试，覆盖率不低于 80%。",
        "topic": "规范",
        "category": "技术"
    },
    {
        "id": "doc4",
        "text": "部署流程：代码合并到 main 分支后自动触发 CI/CD 流水线。"
                "测试环境自动部署，生产环境需要技术负责人审批。"
                "每次发布需填写发布单，记录变更内容和回滚方案。"
                "发布时间窗口为工作日 14:00-17:00，禁止周五下午发布。",
        "topic": "部署",
        "category": "技术"
    },
    {
        "id": "doc5",
        "text": "绩效考核：每季度进行一次绩效评估，分为 S/A/B/C 四个等级。"
                "S 级占比不超过 10%，C 级需要制定改进计划。"
                "绩效与年终奖挂钩：S 级系数 2.0，A 级系数 1.5，B 级系数 1.0，C 级系数 0.5。",
        "topic": "绩效",
        "category": "HR"
    },
]


def main():
    client = get_milvus_client()

    # 删除旧知识库，重建
    if client.has_collection(KB_COLLECTION):
        client.drop_collection(KB_COLLECTION)
        print("已删除旧知识库")

    schema, index_params = _make_schema(client)
    client.create_collection(KB_COLLECTION, schema=schema, index_params=index_params)

    # 1. 分块：每个文档拆为若干 chunk
    all_chunks: list[dict] = []
    for doc in DOCUMENTS:
        chunks = chunk_document(doc, chunk_size=150, overlap=30)
        all_chunks.extend(chunks)
        print(f"  {doc['id']} ({doc['topic']}) → {len(chunks)} 个 chunk")

    # 2. 批量向量化
    print(f"\n加载 BGE 模型，对 {len(all_chunks)} 个 chunk 生成向量...")
    texts   = [c["text"] for c in all_chunks]
    vectors = embed(texts)

    # 3. 填充向量并插入
    for chunk, vec in zip(all_chunks, vectors):
        chunk["vector"] = vec

    client.insert(KB_COLLECTION, all_chunks)
    print(f"知识库重建完成：{len(DOCUMENTS)} 个文档 → {len(all_chunks)} 个 chunk\n")

    # 4. 验证检索（向量检索）
    print("─" * 45)
    print("检索验证（向量检索）：")
    test_queries = [
        "代码单元测试覆盖率要求是多少？",
        "周五下午能不能上线新功能？",
        "出差住宿费最多多少？",
    ]
    for q in test_queries:
        vec     = embed([q])[0]
        results = client.search(
            KB_COLLECTION, [vec],
            limit=1,
            output_fields=["topic", "doc_id", "chunk_index", "text"]
        )
        hit = results[0][0] if results[0] else None
        if hit:
            e = hit["entity"]
            print(f"  问：{q}")
            print(f"  → 【{e['topic']}】{e['doc_id']}_c{e['chunk_index']} | {e['text'][:40]}...")
        print()


if __name__ == "__main__":
    main()
