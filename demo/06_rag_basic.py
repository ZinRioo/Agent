"""
Demo 6: RAG 基础
目标：理解 RAG 的三个核心步骤
  1. Index（建库）：文档切片 → 向量化 → 存入向量数据库
  2. Retrieve（检索）：问题向量化 → 找最相似的文档片段
  3. Generate（生成）：把检索到的内容塞进 prompt → 让模型回答

RAG 解决的问题：模型不知道你的私有数据（内部文档、代码库等）
"""
import os
import chromadb
from openai import OpenAI

os.environ["OPENAI_API_KEY"] = os.environ.get("DEEPSEEK_API_KEY", "")

# LLM 客户端（用于最终生成）
llm = OpenAI(
    api_key=os.environ.get("DEEPSEEK_API_KEY"),
    base_url="https://api.deepseek.com"
)

# 向量数据库客户端（持久化到本地）
chroma_client = chromadb.PersistentClient(path="./chroma_db")


# ── 第一步：准备文档（模拟企业内部知识库）────────────────
DOCUMENTS = [
    {
        "id": "doc1",
        "text": "公司报销流程：员工出差需提前填写出差申请单，经部门主管审批后方可出发。"
                "报销时需提供发票原件、出差申请单及行程单。差旅费报销标准："
                "国内出差住宿费不超过500元/天，餐费不超过100元/天。",
        "metadata": {"category": "HR", "topic": "报销"}
    },
    {
        "id": "doc2",
        "text": "年假政策：员工工作满1年享有5天年假，满3年享有10天年假，满10年享有15天年假。"
                "年假需提前3天申请，经主管批准后方可休假。未使用的年假可在次年3月前补休。",
        "metadata": {"category": "HR", "topic": "假期"}
    },
    {
        "id": "doc3",
        "text": "技术栈规范：后端服务统一使用 Python 3.10+ 或 Go 1.21+。"
                "数据库主库使用 PostgreSQL，缓存使用 Redis。"
                "所有 API 必须遵循 RESTful 规范，并提供 OpenAPI 文档。"
                "代码必须通过单元测试，覆盖率不低于 80%。",
        "metadata": {"category": "技术", "topic": "规范"}
    },
    {
        "id": "doc4",
        "text": "部署流程：代码合并到 main 分支后自动触发 CI/CD 流水线。"
                "测试环境自动部署，生产环境需要技术负责人审批。"
                "每次发布需填写发布单，记录变更内容和回滚方案。"
                "发布时间窗口为工作日 14:00-17:00，禁止周五下午发布。",
        "metadata": {"category": "技术", "topic": "部署"}
    },
    {
        "id": "doc5",
        "text": "绩效考核：每季度进行一次绩效评估，分为 S/A/B/C 四个等级。"
                "S 级占比不超过 10%，C 级需要制定改进计划。"
                "绩效与年终奖挂钩：S 级系数 2.0，A 级系数 1.5，B 级系数 1.0，C 级系数 0.5。",
        "metadata": {"category": "HR", "topic": "绩效"}
    },
]


# ── 第二步：建立向量库（Index 阶段）─────────────────────
def build_index():
    """将文档向量化并存入 ChromaDB"""
    # 如果已存在则删除重建（演示用）
    try:
        chroma_client.delete_collection("company_docs")
    except:
        pass

    collection = chroma_client.create_collection(
        name="company_docs",
        # ChromaDB 默认使用 all-MiniLM-L6-v2 模型做向量化
        # 这是一个本地模型，不需要 API key
    )

    collection.add(
        ids=[doc["id"] for doc in DOCUMENTS],
        documents=[doc["text"] for doc in DOCUMENTS],
        metadatas=[doc["metadata"] for doc in DOCUMENTS]
    )

    print(f"[建库完成] 共索引 {len(DOCUMENTS)} 个文档片段")
    return collection


# ── 第三步：检索（Retrieve 阶段）─────────────────────────
def retrieve(collection, query: str, top_k: int = 2) -> list[dict]:
    """根据问题检索最相关的文档片段"""
    results = collection.query(
        query_texts=[query],
        n_results=top_k
    )

    retrieved = []
    for i in range(len(results["ids"][0])):
        retrieved.append({
            "id": results["ids"][0][i],
            "text": results["documents"][0][i],
            "distance": results["distances"][0][i],  # 距离越小越相似
            "metadata": results["metadatas"][0][i]
        })

    return retrieved


# ── 第四步：生成（Generate 阶段）─────────────────────────
def rag_answer(collection, question: str) -> str:
    """完整的 RAG 流程：检索 + 生成"""
    print(f"\n问题: {question}")
    print("-" * 40)

    # 检索相关文档
    docs = retrieve(collection, question, top_k=2)

    print("检索到的相关片段:")
    for doc in docs:
        print(f"  [{doc['metadata']['topic']}] 相似度: {1 - doc['distance']:.3f}")
        print(f"  {doc['text'][:50]}...")

    # 构建增强 Prompt
    context = "\n\n".join([f"【{doc['metadata']['topic']}】\n{doc['text']}" for doc in docs])

    prompt = f"""请根据以下公司内部文档回答问题。
如果文档中没有相关信息，请明确说明"文档中未找到相关信息"。

===公司文档===
{context}
==============

问题：{question}

请基于文档内容简洁回答："""

    response = llm.chat.completions.create(
        model="deepseek-chat",
        messages=[{"role": "user", "content": prompt}]
    )

    return response.choices[0].message.content


# ── 测试 ─────────────────────────────────────────────────
if __name__ == "__main__":
    # 建库（只需执行一次）
    collection = build_index()
    print()

    # 测试不同问题的检索效果
    questions = [
        "出差住宿费用标准是多少？",
        "工作多少年可以有10天年假？",
        "代码单元测试覆盖率要求是多少？",
        "周五下午可以发布代码吗？",
        "绩效S级的奖金系数是多少？",
    ]

    for q in questions:
        answer = rag_answer(collection, q)
        print(f"\n回答: {answer}")
        print("=" * 50)
