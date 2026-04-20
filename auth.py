"""
API Key 鉴权模块。

存储：api_keys.json（项目根目录）
格式：{"<key>": {"user_id": str, "role": "admin"|"user", "created_at": str}}
"""
import json
import os
import secrets
import datetime

from fastapi import Header, HTTPException, Depends

KEYS_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "api_keys.json")


def load_keys() -> dict:
    """读取 api_keys.json；文件不存在时返回空字典。"""
    if not os.path.exists(KEYS_FILE):
        return {}
    with open(KEYS_FILE, "r", encoding="utf-8") as f:
        return json.load(f)


def save_keys(keys: dict) -> None:
    """原子写入：先写临时文件，再 os.replace。"""
    tmp = KEYS_FILE + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(keys, f, ensure_ascii=False, indent=2)
    os.replace(tmp, KEYS_FILE)


def verify_key(key: str) -> dict | None:
    """验证 key；有效时返回 {"user_id", "role", "created_at"}，否则 None。"""
    return load_keys().get(key)


def create_key(user_id: str, role: str = "user") -> str:
    """生成新 key，持久化后返回 key 字符串。"""
    keys = load_keys()
    new_key = "sk-" + secrets.token_urlsafe(32)
    keys[new_key] = {
        "user_id": user_id,
        "role": role,
        "created_at": datetime.datetime.now(datetime.timezone.utc).isoformat(),
    }
    save_keys(keys)
    return new_key


def delete_key(key: str) -> bool:
    """删除 key；存在返回 True，不存在返回 False。"""
    keys = load_keys()
    if key not in keys:
        return False
    del keys[key]
    save_keys(keys)
    return True


def init_keys() -> None:
    """首次启动时若无任何 key，自动创建 admin key 并打印到控制台。"""
    if load_keys():
        return
    admin_key = create_key("admin", role="admin")
    print(f"\n[AUTH] 首次启动，已生成管理员 Key：{admin_key}")
    print("      请妥善保存，此 Key 只在控制台显示一次。\n")


# ── FastAPI 依赖 ────────────────────────────────────────────

def require_auth(x_api_key: str = Header(...)) -> dict:
    """验证 X-API-Key header；返回 {"user_id": ..., "role": ...}。"""
    user = verify_key(x_api_key)
    if user is None:
        raise HTTPException(status_code=401, detail="Invalid API key")
    return user


def require_admin(user: dict = Depends(require_auth)) -> dict:
    """在 require_auth 基础上要求 role == "admin"，否则 403。"""
    if user.get("role") != "admin":
        raise HTTPException(status_code=403, detail="Admin access required")
    return user
