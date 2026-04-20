"""Unit tests for auth.py key management."""
import auth


def test_create_and_verify_key(tmp_path, monkeypatch):
    monkeypatch.setattr(auth, "KEYS_FILE", str(tmp_path / "api_keys.json"))
    key = auth.create_key("alice", role="user")
    assert key.startswith("sk-")
    user = auth.verify_key(key)
    assert user["user_id"] == "alice"
    assert user["role"] == "user"
    assert "created_at" in user


def test_verify_invalid_key(tmp_path, monkeypatch):
    monkeypatch.setattr(auth, "KEYS_FILE", str(tmp_path / "api_keys.json"))
    assert auth.verify_key("not-a-real-key") is None


def test_delete_key(tmp_path, monkeypatch):
    monkeypatch.setattr(auth, "KEYS_FILE", str(tmp_path / "api_keys.json"))
    key = auth.create_key("bob", role="user")
    assert auth.delete_key(key) is True
    assert auth.verify_key(key) is None
    assert auth.delete_key(key) is False  # already gone


def test_init_keys_creates_admin_when_empty(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(auth, "KEYS_FILE", str(tmp_path / "api_keys.json"))
    auth.init_keys()
    captured = capsys.readouterr()
    assert "[AUTH]" in captured.out
    keys = auth.load_keys()
    assert any(v["role"] == "admin" for v in keys.values())


def test_init_keys_noop_when_keys_exist(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(auth, "KEYS_FILE", str(tmp_path / "api_keys.json"))
    auth.create_key("existing_admin", role="admin")
    auth.init_keys()  # must NOT print or create a second key
    captured = capsys.readouterr()
    assert captured.out == ""
    assert len(auth.load_keys()) == 1


def test_get_mem_collection():
    from kb_config import get_mem_collection
    assert get_mem_collection("alice") == "mem_alice"
    assert get_mem_collection("bob") == "mem_bob"


def test_get_mem_collection_invalid_user_id():
    from kb_config import get_mem_collection
    import pytest
    with pytest.raises(ValueError):
        get_mem_collection("../evil")
    with pytest.raises(ValueError):
        get_mem_collection("user name")
