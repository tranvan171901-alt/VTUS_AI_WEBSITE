import json
import os
import tempfile
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any

DATA_DIR = Path(__file__).resolve().parent.parent / "data"

CHATS_FILE = DATA_DIR / "chats.json"
MEMORY_FILE = DATA_DIR / "memory.json"
FEEDBACK_FILE = DATA_DIR / "feedback.json"
DOCS_FILE = DATA_DIR / "documents.json"


def _now_str() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def _ensure_data_dir() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)


def _atomic_write_json(file_path: Path, payload: Any) -> None:
    _ensure_data_dir()
    serialized = json.dumps(payload, ensure_ascii=False, indent=2)
    fd, tmp_path = tempfile.mkstemp(
        dir=str(DATA_DIR),
        prefix=f".{file_path.stem}_",
        suffix=".tmp",
    )
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(serialized)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_path, file_path)
    except Exception:
        if os.path.exists(tmp_path):
            try:
                os.remove(tmp_path)
            except OSError:
                pass
        raise


def _read_json(file_path: Path, default: Any) -> Any:
    _ensure_data_dir()
    if not file_path.exists():
        return default
    try:
        raw = file_path.read_text(encoding="utf-8").strip()
        if not raw:
            return default
        return json.loads(raw)
    except (json.JSONDecodeError, OSError):
        # Sao lưu file lỗi thay vì làm mất hoàn toàn dấu vết
        try:
            backup_path = file_path.with_suffix(f".corrupt_{int(datetime.now().timestamp())}.bak")
            file_path.replace(backup_path)
        except OSError:
            pass
        return default


def _normalize_chat_entry(chat_id: str, raw_chat: Any, index: int = 0) -> dict[str, Any]:
    now = _now_str()
    if not isinstance(raw_chat, dict):
        raw_chat = {}

    cid = str(raw_chat.get("id") or chat_id or f"chat_{index + 1}")
    title = str(raw_chat.get("title") or f"Cuộc trò chuyện {index + 1}").strip()
    created = str(raw_chat.get("created") or raw_chat.get("created_at") or now)
    updated = str(raw_chat.get("updated") or raw_chat.get("updated_at") or created)

    raw_messages = raw_chat.get("messages")
    messages: list[dict[str, str]] = []
    if isinstance(raw_messages, list):
        for item in raw_messages:
            if isinstance(item, dict) and "role" in item and "content" in item:
                messages.append({
                    "role": str(item["role"]),
                    "content": str(item["content"]),
                })

    return {
        "id": cid,
        "title": title,
        "created": created,
        "updated": updated,
        "messages": messages,
    }


# ==================== HỘI THOẠI (CHATS) ====================

def load_chats() -> dict[str, dict[str, Any]]:
    """Trả về dict {chat_id: chat_dict} để dễ truy cập và sắp xếp theo thời gian cập nhật."""
    raw = _read_json(CHATS_FILE, {})
    normalized: dict[str, dict[str, Any]] = {}

    if isinstance(raw, dict):
        for idx, (cid, chat_data) in enumerate(raw.items()):
            entry = _normalize_chat_entry(str(cid), chat_data, idx)
            normalized[entry["id"]] = entry
    elif isinstance(raw, list):
        for idx, chat_data in enumerate(raw):
            fallback_id = (
                str(chat_data.get("id"))
                if isinstance(chat_data, dict) and chat_data.get("id")
                else f"chat_{idx + 1}"
            )
            entry = _normalize_chat_entry(fallback_id, chat_data, idx)
            normalized[entry["id"]] = entry

    return normalized


def save_chats(chats: Any) -> dict[str, dict[str, Any]]:
    """Lưu hội thoại an toàn (nhận cả dict lẫn list)."""
    normalized: dict[str, dict[str, Any]] = {}
    if isinstance(chats, dict):
        for idx, (cid, chat_data) in enumerate(chats.items()):
            entry = _normalize_chat_entry(str(cid), chat_data, idx)
            normalized[entry["id"]] = entry
    elif isinstance(chats, list):
        for idx, chat_data in enumerate(chats):
            fallback_id = (
                str(chat_data.get("id"))
                if isinstance(chat_data, dict) and chat_data.get("id")
                else f"chat_{idx + 1}"
            )
            entry = _normalize_chat_entry(fallback_id, chat_data, idx)
            normalized[entry["id"]] = entry

    _atomic_write_json(CHATS_FILE, normalized)
    return normalized


def new_chat(chats: Any = None, title: str | None = None) -> str:
    """Tạo đoạn chat mới, lưu xuống đĩa và trả về chat_id."""
    chat_map = save_chats(chats) if chats is not None else load_chats()
    cid = str(uuid.uuid4())[:8]
    now = _now_str()
    chat_title = (title or f"Cuộc trò chuyện {len(chat_map) + 1}").strip()

    chat_map[cid] = {
        "id": cid,
        "title": chat_title,
        "created": now,
        "updated": now,
        "messages": [],
    }
    _atomic_write_json(CHATS_FILE, chat_map)

    if isinstance(chats, dict):
        chats.clear()
        chats.update(chat_map)
    elif isinstance(chats, list):
        chats.clear()
        chats.extend(get_sorted_chats(chat_map))

    return cid


def append_message(chats: dict[str, dict[str, Any]], chat_id: str, role: str, content: str) -> None:
    """Thêm 1 tin nhắn vào đoạn chat, tự đặt tiêu đề từ tin nhắn đầu và cập nhật mốc thời gian."""
    if chat_id not in chats:
        new_chat(chats)
    chat = chats[chat_id]
    clean_content = str(content)
    chat.setdefault("messages", []).append({"role": role, "content": clean_content})
    chat["updated"] = _now_str()

    default_prefix = "Cuộc trò chuyện "
    if role == "user" and (not chat.get("title") or chat["title"].startswith(default_prefix)):
        short_title = " ".join(clean_content.strip().split())[:36]
        if short_title:
            chat["title"] = short_title + ("..." if len(clean_content.strip()) > 36 else "")

    save_chats(chats)


def delete_chat(chats: dict[str, dict[str, Any]], chat_id: str) -> str | None:
    """Xóa một đoạn chat và trả về chat_id tiếp theo (hoặc tạo mới nếu hết)."""
    if chat_id in chats:
        del chats[chat_id]
    save_chats(chats)
    if not chats:
        return new_chat(chats)
    sorted_items = get_sorted_chats(chats)
    return sorted_items[0][0]


def get_sorted_chats(chats: Any) -> list[tuple[str, dict[str, Any]]]:
    """Trả về danh sách (chat_id, chat_dict) đã sắp xếp mới nhất lên trước."""
    if isinstance(chats, dict):
        items = [
            (str(cid), _normalize_chat_entry(str(cid), c, i))
            for i, (cid, c) in enumerate(chats.items())
        ]
    elif isinstance(chats, list):
        items = []
        for i, c in enumerate(chats):
            entry = _normalize_chat_entry(f"chat_{i + 1}", c, i)
            items.append((entry["id"], entry))
    else:
        return []

    return sorted(items, key=lambda pair: pair[1].get("updated", ""), reverse=True)


# ==================== TRÍ NHỚ DÀI HẠN (MEMORY) ====================

def load_memories() -> list[str]:
    """Trả về danh sách trí nhớ dạng chuỗi sạch để ghép vào system prompt."""
    raw = _read_json(MEMORY_FILE, [])
    result: list[str] = []
    if isinstance(raw, list):
        for item in raw:
            if isinstance(item, str) and item.strip():
                result.append(" ".join(item.strip().split()))
            elif isinstance(item, dict) and str(item.get("content", "")).strip():
                result.append(" ".join(str(item["content"]).strip().split()))
    return result


def save_memories(memories: list[str]) -> list[str]:
    """Lưu danh sách trí nhớ đã lọc trùng và chuẩn hóa."""
    cleaned: list[str] = []
    seen: set[str] = set()
    for m in memories or []:
        text = " ".join(str(m).strip().split())
        key = text.lower()
        if text and key not in seen:
            seen.add(key)
            cleaned.append(text)
    _atomic_write_json(MEMORY_FILE, cleaned)
    return cleaned


def add_memory(note: str) -> tuple[bool, list[str]]:
    """Thêm ghi nhớ mới nếu chưa tồn tại. Trả về (da_them_moi, danh_sach_hien_tai)."""
    text = " ".join(str(note).strip().split())
    current = load_memories()
    if not text:
        return False, current
    if text.lower() in {item.lower() for item in current}:
        return False, current
    current.append(text)
    updated = save_memories(current)
    return True, updated


def remove_memory(index_1_based: int) -> tuple[bool, list[str]]:
    """Xóa trí nhớ theo số thứ tự bắt đầu từ 1."""
    current = load_memories()
    idx = index_1_based - 1
    if idx < 0 or idx >= len(current):
        return False, current
    current.pop(idx)
    updated = save_memories(current)
    return True, updated


# ==================== PHẢN HỒI & TÀI LIỆU (CHO CÁC BƯỚC SAU) ====================

def load_feedback() -> list[dict[str, Any]]:
    raw = _read_json(FEEDBACK_FILE, [])
    return raw if isinstance(raw, list) else []


def add_feedback(question: str, answer: str, rating: int, note: str = "") -> None:
    items = load_feedback()
    items.append({
        "time": _now_str(),
        "question": question,
        "answer": answer,
        "rating": rating,
        "note": note.strip(),
    })
    _atomic_write_json(FEEDBACK_FILE, items)


def load_documents() -> dict[str, dict[str, Any]]:
    raw = _read_json(DOCS_FILE, {})
    return raw if isinstance(raw, dict) else {}


def save_documents(docs: dict[str, dict[str, Any]]) -> None:
    _atomic_write_json(DOCS_FILE, docs if isinstance(docs, dict) else {})
def load_history(chat_id: str | None = None) -> list[dict[str, str]]:
    """
    Trả về lịch sử tin nhắn dạng list [{"role": ..., "content": ...}].
    Nếu truyền `chat_id`, lấy lịch sử của đoạn chat đó; nếu không truyền,
    lấy lịch sử của đoạn chat mới nhất (hoặc trả về [] nếu chưa có).
    """
    chats = load_chats()
    if not chats:
        return []

    target_chat: dict[str, Any] | None = None
    if chat_id and chat_id in chats:
        target_chat = chats[chat_id]
    else:
        sorted_items = get_sorted_chats(chats)
        if sorted_items:
            target_chat = sorted_items[0][1]

    if not isinstance(target_chat, dict):
        return []

    raw_messages = target_chat.get("messages", [])
    if not isinstance(raw_messages, list):
        return []

    history: list[dict[str, str]] = []
    for item in raw_messages:
        if isinstance(item, dict) and "role" in item and "content" in item:
            history.append({
                "role": str(item["role"]),
                "content": str(item["content"]),
            })
    return history


def save_message(role: str, content: str, chat_id: str | None = None) -> str:
    """
    Lưu một tin nhắn (role + content) xuống file `chats.json`.
    Nếu chưa có `chat_id` hợp lệ, tự dùng đoạn chat gần nhất hoặc tạo mới.
    Trả về `chat_id` đã lưu.
    """
    chats = load_chats()
    target_id = chat_id

    if not target_id or target_id not in chats:
        sorted_items = get_sorted_chats(chats)
        if sorted_items:
            target_id = sorted_items[0][0]
        else:
            target_id = new_chat(chats)

    append_message(chats, target_id, role, content)
    return target_id
    # ==================== TƯƠNG THÍCH VỚI app.py (DẠNG CHUỖI) ====================

def load_memory() -> str:
    """Trả về toàn bộ trí nhớ dài hạn dưới dạng chuỗi để hiển thị trên UI."""
    items = load_memories()
    return "\n".join(items)


def save_memory(text: str) -> str:
    """Lưu nội dung ô Trí nhớ dài hạn (mỗi dòng là một ghi nhớ)."""
    lines = [line.strip() for line in (text or "").splitlines() if line.strip()]
    saved = save_memories(lines)
    return "\n".join(saved)
