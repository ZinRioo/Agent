"""
Build or incrementally update the knowledge base from external sources.

Usage:
    python rebuild_kb.py
"""
from __future__ import annotations

import json
import os

from kb_config import get_db_client, embed, _make_schema, KB_COLLECTION
from loaders import load_documents_from_source
from rag_pipeline import chunk_document


BASE_DIR = os.path.dirname(os.path.abspath(__file__))
SOURCES_CONFIG_PATH = os.path.join(BASE_DIR, "config", "kb_sources.json")


def load_source_configs() -> list[dict]:
    with open(SOURCES_CONFIG_PATH, encoding="utf-8") as f:
        sources = json.load(f)

    resolved = []
    for source in sources:
        item = dict(source)
        item["path"] = os.path.abspath(os.path.join(BASE_DIR, source["path"]))
        resolved.append(item)
    return resolved


def load_documents() -> list[dict]:
    all_docs: list[dict] = []
    for source in load_source_configs():
        docs = load_documents_from_source(source)
        print(f"Loaded {len(docs)} documents from {source['path']}")
        all_docs.extend(docs)
    return all_docs


def ensure_kb_collection(client):
    if not client.has_collection(KB_COLLECTION):
        schema, index_params = _make_schema(client)
        client.create_collection(KB_COLLECTION, schema=schema, index_params=index_params)


def load_existing_chunk_rows(client) -> list[dict]:
    if not client.has_collection(KB_COLLECTION):
        return []
    return client.query(
        KB_COLLECTION,
        filter='id != ""',
        output_fields=["id", "doc_id", "content_hash", "title", "source_path", "source_type"],
    )


def group_existing_docs(rows: list[dict]) -> dict[str, dict]:
    grouped: dict[str, dict] = {}
    for row in rows:
        doc_id = row.get("doc_id")
        if not doc_id:
            continue
        entry = grouped.setdefault(
            doc_id,
            {
                "content_hash": row.get("content_hash", ""),
                "chunk_ids": [],
                "title": row.get("title", ""),
                "source_path": row.get("source_path", ""),
                "source_type": row.get("source_type", ""),
            },
        )
        entry["chunk_ids"].append(row["id"])
        if not entry["content_hash"] and row.get("content_hash"):
            entry["content_hash"] = row["content_hash"]
    return grouped


def collect_changed_docs(documents: list[dict], existing_docs: dict[str, dict]):
    new_docs = []
    changed_docs = []
    unchanged_docs = []

    for doc in documents:
        existing = existing_docs.get(doc["id"])
        if existing is None:
            new_docs.append(doc)
        elif existing.get("content_hash") != doc.get("content_hash"):
            changed_docs.append(doc)
        else:
            unchanged_docs.append(doc)

    return new_docs, changed_docs, unchanged_docs


def build_chunks(documents: list[dict]) -> tuple[list[dict], list[dict]]:
    all_children: list[dict] = []
    all_parents:  list[dict] = []
    for doc in documents:
        children, parents = chunk_document(doc)
        all_children.extend(children)
        all_parents.extend(parents)
        print(f"  {doc['id']} ({doc['title']}) -> {len(children)} child chunks, {len(parents)} parent chunks")
    return all_children, all_parents


def sanity_check(client):
    print("-" * 45)
    print("Sanity check")
    for query in ["年假政策", "报销标准", "部署流程"]:
        vec = embed([query])[0]
        results = client.search(
            KB_COLLECTION,
            [vec],
            limit=1,
            output_fields=["title", "topic", "source_path", "doc_id", "chunk_index", "text"],
        )
        hit = results[0][0] if results and results[0] else None
        if not hit:
            print(f"  Q: {query}\n  -> no hit\n")
            continue
        entity = hit["entity"]
        print(f"  Q: {query}")
        print(
            "  -> "
            f"{entity.get('title', entity.get('doc_id'))} | "
            f"{entity.get('source_path', '')} | "
            f"{entity.get('text', '')[:40]}..."
        )
        print()


def main():
    client = get_db_client()
    ensure_kb_collection(client)

    documents = load_documents()
    if not documents:
        raise RuntimeError("No documents found. Put .md/.txt/.json files under ./docs first.")

    existing_rows = load_existing_chunk_rows(client)
    existing_docs = group_existing_docs(existing_rows)
    current_doc_ids = {doc["id"] for doc in documents}
    # 只管理本地文件来源的 doc，忽略 huggingface 等其他来源，避免误删
    file_doc_ids = {
        doc_id for doc_id, info in existing_docs.items()
        if info.get("source_type") == "file"
    }
    deleted_doc_ids = file_doc_ids - current_doc_ids

    new_docs, changed_docs, unchanged_docs = collect_changed_docs(documents, existing_docs)
    docs_to_upsert = new_docs + changed_docs

    print(
        f"KB sync plan: {len(new_docs)} new, "
        f"{len(changed_docs)} changed, "
        f"{len(unchanged_docs)} unchanged, "
        f"{len(deleted_doc_ids)} deleted"
    )

    # 删除过时的子块（向量索引）和父块（侧表）
    delete_ids: list[str] = []
    for doc_id in deleted_doc_ids:
        delete_ids.extend(existing_docs[doc_id]["chunk_ids"])
    for doc in changed_docs:
        delete_ids.extend(existing_docs.get(doc["id"], {}).get("chunk_ids", []))

    if delete_ids:
        client.delete(KB_COLLECTION, ids=delete_ids)
        print(f"Deleted {len(delete_ids)} stale child chunks")

    doc_ids_to_clean = list(deleted_doc_ids) + [doc["id"] for doc in changed_docs]
    if doc_ids_to_clean:
        client.delete_parents_by_doc_id(KB_COLLECTION, doc_ids_to_clean)
        print(f"Deleted parent chunks for {len(doc_ids_to_clean)} docs")

    if docs_to_upsert:
        children, parents = build_chunks(docs_to_upsert)
        print(f"\nEmbedding {len(children)} child chunks...")
        vectors = embed([c["text"] for c in children])
        for chunk, vec in zip(children, vectors):
            chunk["vector"] = vec
        client.insert(KB_COLLECTION, children)
        print(f"Inserted {len(children)} child chunks from {len(docs_to_upsert)} documents")
        if parents:
            client.insert_parents(KB_COLLECTION, parents)
            print(f"Stored {len(parents)} parent chunks")
    else:
        print("No changed documents detected, skipping embeddings")

    total_docs = len(documents)
    final_rows = load_existing_chunk_rows(client)
    print(
        f"Knowledge base sync complete: {total_docs} docs tracked, "
        f"{len(final_rows)} chunks stored\n"
    )
    sanity_check(client)


if __name__ == "__main__":
    main()
