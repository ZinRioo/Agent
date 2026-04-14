from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path


SUPPORTED_EXTENSIONS = {".md", ".txt", ".json"}


def _normalize_text(text: str) -> str:
    lines = [line.strip() for line in text.replace("\r\n", "\n").split("\n")]
    compact = "\n".join(line for line in lines if line)
    return compact.strip()


def _read_text_file(path: Path) -> str:
    return path.read_text(encoding="utf-8")


def _read_json_file(path: Path) -> str:
    data = json.loads(path.read_text(encoding="utf-8"))
    return json.dumps(data, ensure_ascii=False, indent=2)


def _read_file(path: Path) -> str:
    suffix = path.suffix.lower()
    if suffix in {".md", ".txt"}:
        return _read_text_file(path)
    if suffix == ".json":
        return _read_json_file(path)
    raise ValueError(f"Unsupported file type: {path.suffix}")


def _make_doc_id(relative_path: str) -> str:
    stem = Path(relative_path).stem.lower().replace(" ", "_")
    digest = hashlib.md5(relative_path.encode("utf-8")).hexdigest()[:8]
    return f"{stem}_{digest}"


def _make_content_hash(text: str) -> str:
    return hashlib.md5(text.encode("utf-8")).hexdigest()


def load_documents_from_source(source: dict) -> list[dict]:
    base_path = Path(source["path"]).resolve()
    category = source.get("category", "external")

    if not base_path.exists():
        raise FileNotFoundError(f"Knowledge source path not found: {base_path}")

    docs: list[dict] = []
    for file_path in sorted(base_path.rglob("*")):
        if not file_path.is_file():
            continue
        if file_path.name.startswith("."):
            continue
        if file_path.suffix.lower() not in SUPPORTED_EXTENSIONS:
            continue

        raw_text = _read_file(file_path)
        text = _normalize_text(raw_text)
        if not text:
            continue

        relative_path = file_path.relative_to(base_path).as_posix()
        docs.append(
            {
                "id": _make_doc_id(relative_path),
                "text": text,
                "content_hash": _make_content_hash(text),
                "topic": file_path.stem,
                "category": category,
                "title": file_path.name,
                "source_type": "file",
                "source_path": relative_path,
            }
        )

    return docs
