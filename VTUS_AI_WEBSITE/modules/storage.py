from __future__ import annotations

import json
import os
from pathlib import Path
import re
from typing import Any

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
DATA_DIR.mkdir(parents=True, exist_ok=True)

MEMORY_FILE = DATA_DIR / "long_term_memory.json"
LEGACY_MEMORY_TXT = DATA_DIR / "memory.txt"
USERS_FILE = DATA_DIR / "users.json"

_SAFE_KEY_RE = re.compile(r"[^A-Za-z0-9_@.-]+")


def _sanitize_user_key(user_key: str | None) -> str:
    raw = (user_key or "").strip()
    if not raw:
        return "default"
    cleaned = _SAFE_KEY_RE.sub("_", raw).strip("._-")
    return (cleaned[:64] or "default")


def _memory_path_for(user_key: str | None = None) -> Path:
    safe = _sanitize_user_key(user_key)
    if safe == "default":
        return MEMORY_FILE
    user_dir = DATA_DIR / "memories"
    user_dir.mkdir(parents=True, exist_ok=True)
    target = (user_dir / f"{safe}.json").resolve()
    if target.parent != user_dir.resolve():
        return MEMORY_FILE
    return target


def _atomic_write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    content = json.dumps(payload, ensure_ascii=False, indent=2)
    tmp_path.write_text(content, encoding="utf-8")
    tmp_path.replace(path)


def _read_json_safe(path: Path, default: Any) -> Any:
    if not path.exists():
        return default
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:  # noqa: BLE001
        return default


_read_json = _read_json_safe


def load_memory(user_key: str | None = None) -> str:
    path = _memory_path_for(user_key)
    data = _read_json_safe(path, None)
    if isinstance(data, dict) and isinstance(data.get("memory"), str):
        return data["memory"].strip()
    if isinstance(data, str):
        return data.strip()

    if _sanitize_user_key(user_key) == "default" and LEGACY_MEMORY_TXT.exists():
        try:
            legacy_txt = LEGACY_MEMORY_TXT.read_text(encoding="utf-8").strip()
            if legacy_txt:
                save_memory(legacy_txt, user_key=user_key)
                return legacy_txt
        except Exception:  # noqa: BLE001
            pass
    return ""


def save_memory(memory_text: str, user_key: str | None = None) -> str:
    cleaned = (memory_text or "").strip()
    path = _memory_path_for(user_key)
    _atomic_write_json(path, {"memory": cleaned})
    if _sanitize_user_key(user_key) == "default":
        try:
            LEGACY_MEMORY_TXT.write_text(cleaned, encoding="utf-8")
        except OSError:
            pass
    return cleaned


def append_memory_note(note: str, user_key: str | None = None) -> str:
    clean_note = (note or "").strip()
    current = load_memory(user_key=user_key)
    if not clean_note:
        return current
    if clean_note in current:
        return current
    merged = f"{current}\n- {clean_note}".strip() if current else f"- {clean_note}"
    return save_memory(merged, user_key=user_key)


def load_users() -> dict[str, Any]:
    data = _read_json_safe(USERS_FILE, {})
    return data if isinstance(data, dict) else {}


def save_users(users_map: dict[str, Any]) -> None:
    safe_map = users_map if isinstance(users_map, dict) else {}
    _atomic_write_json(USERS_FILE, safe_map)
