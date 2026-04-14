  使用步骤：

  1. 启动 Milvus
  docker compose up -d
                                                                                                                                                                                                              
  等待约 30 秒让 Milvus 完全启动，可以用这个检查是否就绪：  
  curl http://localhost:9091/healthz
  返回 {"status":"healthy"} 即可。

  2. 重建知识库
  python rebuild_kb.py

  3. 启动服务
  python -m uvicorn app:app --reload --port 8000

  4. 旧 chroma_db 可以删掉了
  rm -rf chroma_db vector_db

  ---
  如果 Milvus 地址不是默认的 localhost:19530，可以通过环境变量覆盖：
  set MILVUS_URI=http://your-host:19530