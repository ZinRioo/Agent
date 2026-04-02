from langchain.document_loaders import (
    PyMuPDFLoader,      # PDF
    Docx2txtLoader,     # Word
    TextLoader,         # TXT
    DirectoryLoader,    # 整个文件夹
)
from langchain.text_splitter import RecursiveCharacterTextSplitter
import os

# 1. 加载整个文件夹的文档
loader = DirectoryLoader(
    "./docs",           # 把所有文档丢进这个文件夹
    glob="**/*.pdf",    # 支持 *.pdf / *.docx / *.txt
    loader_cls=PyMuPDFLoader
)
documents = loader.load()

# 2. 自动切分
splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,      # 每块500字
    chunk_overlap=50,    # 相邻块重叠50字，避免语义截断
)
chunks = splitter.split_documents(documents)

print(f"共切分出 {len(chunks)} 个 chunk")

# 3. 转成你现在的 DOCUMENTS 格式
DOCUMENTS = [
    {
        "id":       i,
        "text":     chunk.page_content,
        "topic":    chunk.metadata.get("source", "未知"),
        "category": "自动导入",
    }
    for i, chunk in enumerate(chunks)
]

# 4. 后续直接接你现有的建库代码
vectors = embed([d["text"] for d in DOCUMENTS])
# ... 插入 Milvus
```

---

### 支持的文件类型

| 文件类型 | Loader |
|----------|--------|
| PDF | `PyMuPDFLoader` |
| Word(.docx) | `Docx2txtLoader` |
| TXT / MD | `TextLoader` |
| Excel | `UnstructuredExcelLoader` |
| 网页 URL | `WebBaseLoader` |
| 整个文件夹 | `DirectoryLoader` |

---

### 关于 Chunk 大小怎么选
```
chunk_size 太小（<200字）→ 上下文不足，检索到片段没意义
chunk_size 太大（>1000字）→ 语义模糊，检索精度下降
chunk_overlap 建议 10%～15% 的 chunk_size