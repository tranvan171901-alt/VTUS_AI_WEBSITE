from __future__ import annotations

"""
modules/shared_store.py
Kho lưu trữ dùng chung bằng SQLite cho toàn bộ VTUS AI:
- Lưu trữ phiên trò chuyện (sessions) và tin nhắn (messages) bền vững qua khởi động lại / deploy lại.
- Phân tách dữ liệu theo user_key.
- Chống trùng lặp tin nhắn (message_id + turn_hash) và cập nhật nguyên tử (atomic transactions).
- Lưu nhật ký lỗi, chuyển model, quota và thực thi công cụ (đã che giấu API key).
- Tự động nhập (migrate) các file JSON cũ trong data/sessions/*.json vào SQLite.
"""

from contextlib import contextmanager
from datetime import datetime
import hashlib
import io
import json
from pathlib import Path
import re
import sqlite3
import threading
import time
from typing import Any, Dict, Iterator, List, Optional
import uuid
import zipfile

from modules import config, storage
from modules.security import redact_secrets

SHARED_DB = config.SHARED_DB
EVENT_LOG_FILE = config.LOGS_DIR / "vtus_events.log"
_DB_LOCK = threading.RLock()


@contextmanager
def _connect(db_path: Path | None = None) -> Iterator[sqlite3.Connection]:
    target = db_path or SHARED_DB
    target.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(target), check_same_thread=False)
    try:
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA foreign_keys=ON")
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS chat_sessions (
                session_id TEXT NOT NULL,
                user_key TEXT NOT NULL,
                title TEXT NOT NULL,
                pinned INTEGER NOT NULL DEFAULT 0,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                PRIMARY KEY (user_key, session_id)
            )
            """
        )
        # Migration an toàn cho database cũ chưa có cột pinned
        cols = {str(r["name"]) for r in conn.execute("PRAGMA table_info(chat_sessions)").fetchall()}
        if "pinned" not in cols:
            conn.execute("ALTER TABLE chat_sessions ADD COLUMN pinned INTEGER NOT NULL DEFAULT 0")
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS chat_messages (
                id TEXT NOT NULL,
                session_id TEXT NOT NULL,
                user_key TEXT NOT NULL,
                seq INTEGER NOT NULL,
                role TEXT NOT NULL,
                content TEXT NOT NULL,
                model_used TEXT NOT NULL DEFAULT '',
                provider_used TEXT NOT NULL DEFAULT '',
                turn_hash TEXT NOT NULL DEFAULT '',
                meta_json TEXT NOT NULL DEFAULT '{}',
                created_at TEXT NOT NULL,
                PRIMARY KEY (user_key, session_id, id),
                FOREIGN KEY (user_key, session_id)
                    REFERENCES chat_sessions(user_key, session_id)
                    ON DELETE CASCADE
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS event_logs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_key TEXT NOT NULL,
                session_id TEXT NOT NULL DEFAULT '',
                level TEXT NOT NULL,
                category TEXT NOT NULL,
                provider TEXT NOT NULL DEFAULT '',
                model TEXT NOT NULL DEFAULT '',
                message TEXT NOT NULL,
                meta_json TEXT NOT NULL DEFAULT '{}',
                created_at TEXT NOT NULL
            )
            """
        )
        conn.execute("CREATE INDEX IF NOT EXISTS idx_cs_user_upd ON chat_sessions(user_key, updated_at DESC)")
        conn.execute("CREATE INDEX IF NOT EXISTS idx_cm_sess_seq ON chat_messages(user_key, session_id, seq ASC)")
        conn.execute("CREATE INDEX IF NOT EXISTS idx_ev_user_ts ON event_logs(user_key, id DESC)")
        conn.commit()
        yield conn
    finally:
        conn.close()


def _now_iso() -> str:
    return datetime.now().isoformat(timespec="seconds")


def _msg_turn_hash(role: str, content: str) -> str:
    norm = f"{role.strip().lower()}::{' '.join((content or '').strip().split())}"
    return hashlib.sha256(norm.encode("utf-8")).hexdigest()[:24]


def _extract_provider_from_model(model_used: str) -> str:
    raw = (model_used or "").strip()
    if ":" in raw:
        return raw.split(":", 1)[0].lower()
    lower = raw.lower()
    for p in ("gemini", "groq", "nvidia", "openrouter"):
        if p in lower:
            return p
    if "nv " in lower or lower.startswith("nv"):
        return "nvidia"
    if "or " in lower or lower.startswith("or"):
        return "openrouter"
    return ""


def _serialize_message_row(row: sqlite3.Row) -> Dict[str, Any]:
    try:
        meta = json.loads(row["meta_json"] or "{}")
    except Exception:
        meta = {}
    if not isinstance(meta, dict):
        meta = {}
    msg: Dict[str, Any] = {
        "id": str(row["id"]),
        "role": str(row["role"]),
        "content": str(row["content"]),
    }
    if row["model_used"]:
        msg["model_used"] = str(row["model_used"])
    if row["provider_used"]:
        msg["provider_used"] = str(row["provider_used"])
    for k, v in meta.items():
        if k not in msg and v is not None:
            msg[k] = v
    return msg


def _mirror_session_json(record: Dict[str, Any], user_key: str, sessions_dir: Path | None = None) -> None:
    """Giữ bản sao JSON tương thích ngược (chỉ cho user mặc định hoặc thư mục riêng)."""
    if storage._sanitize_user_key(user_key) != "default":
        return
    s_dir = sessions_dir or config.SESSIONS_DIR
    s_dir.mkdir(parents=True, exist_ok=True)
    safe_id = "".join(ch for ch in str(record.get("id") or "") if ch.isalnum() or ch in ("-", "_")) or "default"
    path = (s_dir / f"{safe_id}.json").resolve()
    if path.parent != s_dir.resolve():
        return
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(path)


def migrate_json_sessions(
    *,
    user_key: str = "default",
    sessions_dir: Path | None = None,
    db_path: Path | None = None,
) -> int:
    """Nhập toàn bộ phiên trò chuyện JSON cũ vào SQLite một lần an toàn."""
    u_key = storage._sanitize_user_key(user_key)
    if u_key != "default":
        return 0
    s_dir = sessions_dir or config.SESSIONS_DIR
    if not s_dir.is_dir():
        return 0

    imported = 0
    for path in sorted(s_dir.glob("*.json")):
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            continue
        if not isinstance(data, dict) or not data.get("id"):
            continue
        sid = str(data["id"])
        title = str(data.get("title") or "Cuộc trò chuyện mới")
        updated_at = str(data.get("updated_at") or _now_iso())
        msgs = data.get("messages") if isinstance(data.get("messages"), list) else []

        with _DB_LOCK:
            with _connect(db_path) as conn:
                exists = conn.execute(
                    "SELECT 1 FROM chat_sessions WHERE user_key = ? AND session_id = ?",
                    (u_key, sid),
                ).fetchone()
                if exists is not None:
                    continue
                conn.execute(
                    """
                    INSERT INTO chat_sessions (session_id, user_key, title, created_at, updated_at)
                    VALUES (?, ?, ?, ?, ?)
                    """,
                    (sid, u_key, title, updated_at, updated_at),
                )
                for seq, m in enumerate(msgs):
                    if not isinstance(m, dict):
                        continue
                    mid = str(m.get("id") or f"{sid}_{seq}")
                    role = str(m.get("role") or "user")
                    content = str(m.get("content") or "")
                    model_used = str(m.get("model_used") or "")
                    provider_used = str(m.get("provider_used") or _extract_provider_from_model(model_used))
                    extra = {
                        k: v
                        for k, v in m.items()
                        if k not in ("id", "role", "content", "model_used", "provider_used")
                    }
                    conn.execute(
                        """
                        INSERT OR IGNORE INTO chat_messages
                        (id, session_id, user_key, seq, role, content, model_used, provider_used, turn_hash, meta_json, created_at)
                        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            mid,
                            sid,
                            u_key,
                            seq,
                            role,
                            content,
                            model_used,
                            provider_used,
                            _msg_turn_hash(role, content),
                            json.dumps(extra, ensure_ascii=False),
                            updated_at,
                        ),
                    )
                conn.commit()
                imported += 1
    return imported


def clean_session_title(raw_title: str, default: str = "Cuộc trò chuyện mới") -> str:
    """Loại bỏ tiền tố/đuôi '.txt' khỏi tên phiên & tiêu đề chat mặc định."""
    t = " ".join(str(raw_title or "").strip().split())
    if not t:
        return default
    # Loại bỏ tiền tố ".txt" lặp lại nếu có (vd: ".txt", ".txt - Nội dung", ".txt báo cáo")
    for _ in range(2):
        t_new = re.sub(r"^\s*\.txt(?:\s*[:\-–—_]\s*|\s+|$)", "", t, flags=re.IGNORECASE).strip()
        if t_new == t:
            break
        t = t_new
    # Nếu tiêu đề bắt đầu bằng "ten_file.txt" thì bỏ đuôi ".txt" ở tên hiển thị
    t = re.sub(r"\.txt(?=\s|$|[:\-–—.,;!?])", "", t, flags=re.IGNORECASE).strip(" :-–—_")
    t = " ".join(t.split())
    return t or default


def create_session(
    title: str = "Cuộc trò chuyện mới",
    *,
    user_key: str = "default",
    session_id: str | None = None,
    pinned: bool = False,
    db_path: Path | None = None,
    sessions_dir: Path | None = None,
) -> Dict[str, Any]:
    u_key = storage._sanitize_user_key(user_key)
    sid = (session_id or uuid.uuid4().hex[:8]).strip()
    now = _now_iso()
    clean_t = clean_session_title(title)
    record = {"id": sid, "title": clean_t, "pinned": bool(pinned), "updated_at": now, "messages": []}
    with _DB_LOCK:
        with _connect(db_path) as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO chat_sessions (session_id, user_key, title, pinned, created_at, updated_at)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (sid, u_key, clean_t, 1 if pinned else 0, now, now),
            )
            conn.commit()
    _mirror_session_json(record, u_key, sessions_dir=sessions_dir)
    return record


def list_sessions(
    *,
    user_key: str = "default",
    db_path: Path | None = None,
    sessions_dir: Path | None = None,
) -> List[Dict[str, Any]]:
    u_key = storage._sanitize_user_key(user_key)
    migrate_json_sessions(user_key=u_key, sessions_dir=sessions_dir, db_path=db_path)

    with _DB_LOCK:
        with _connect(db_path) as conn:
            sess_rows = conn.execute(
                """
                SELECT session_id, title, COALESCE(pinned, 0) AS pinned, updated_at
                FROM chat_sessions
                WHERE user_key = ?
                ORDER BY COALESCE(pinned, 0) DESC, updated_at DESC
                """,
                (u_key,),
            ).fetchall()
            out: List[Dict[str, Any]] = []
            dirty_titles: List[tuple[str, str]] = []
            for sr in sess_rows:
                sid = str(sr["session_id"])
                raw_t = str(sr["title"] or "Cuộc trò chuyện mới")
                clean_t = clean_session_title(raw_t)
                if clean_t != raw_t:
                    dirty_titles.append((clean_t, sid))
                msg_rows = conn.execute(
                    """
                    SELECT id, role, content, model_used, provider_used, meta_json
                    FROM chat_messages
                    WHERE user_key = ? AND session_id = ?
                    ORDER BY seq ASC
                    """,
                    (u_key, sid),
                ).fetchall()
                out.append(
                    {
                        "id": sid,
                        "title": clean_t,
                        "pinned": bool(sr["pinned"]),
                        "updated_at": str(sr["updated_at"] or ""),
                        "messages": [_serialize_message_row(mr) for mr in msg_rows],
                    }
                )
            if dirty_titles:
                for new_t, sid in dirty_titles:
                    conn.execute(
                        "UPDATE chat_sessions SET title = ? WHERE user_key = ? AND session_id = ?",
                        (new_t, u_key, sid),
                    )
                conn.commit()
    if not out:
        out.append(create_session(user_key=u_key, db_path=db_path, sessions_dir=sessions_dir))
    return out


def set_session_pinned(
    session_id: str,
    pinned: bool,
    *,
    user_key: str = "default",
    db_path: Path | None = None,
) -> None:
    u_key = storage._sanitize_user_key(user_key)
    with _DB_LOCK:
        with _connect(db_path) as conn:
            conn.execute(
                "UPDATE chat_sessions SET pinned = ? WHERE user_key = ? AND session_id = ?",
                (1 if pinned else 0, u_key, session_id),
            )
            conn.commit()


def rename_session(
    session_id: str,
    new_title: str,
    *,
    user_key: str = "default",
    db_path: Path | None = None,
) -> str:
    u_key = storage._sanitize_user_key(user_key)
    clean_t = clean_session_title(new_title)
    with _DB_LOCK:
        with _connect(db_path) as conn:
            conn.execute(
                "UPDATE chat_sessions SET title = ? WHERE user_key = ? AND session_id = ?",
                (clean_t, u_key, session_id),
            )
            conn.commit()
    return clean_t


def group_sessions_by_time(sessions: List[Dict[str, Any]]) -> List[tuple[str, List[Dict[str, Any]]]]:
    """Gom nhóm hội thoại theo: Đã ghim / Hôm nay / 7 ngày qua / Cũ hơn."""
    today = datetime.now().date()
    pinned_list: List[Dict[str, Any]] = []
    today_list: List[Dict[str, Any]] = []
    week_list: List[Dict[str, Any]] = []
    older_list: List[Dict[str, Any]] = []

    for s in sessions:
        if s.get("pinned"):
            pinned_list.append(s)
            continue
        raw_ts = str(s.get("updated_at") or "").strip()
        days_ago: Optional[int] = None
        if raw_ts:
            try:
                dt = datetime.fromisoformat(raw_ts.replace("Z", "+00:00"))
                days_ago = (today - dt.date()).days
            except Exception:
                days_ago = None
        if days_ago is not None and days_ago <= 0:
            today_list.append(s)
        elif days_ago is not None and days_ago <= 7:
            week_list.append(s)
        else:
            older_list.append(s)

    groups: List[tuple[str, List[Dict[str, Any]]]] = []
    if pinned_list:
        groups.append(("Đã ghim", pinned_list))
    if today_list:
        groups.append(("Hôm nay", today_list))
    if week_list:
        groups.append(("7 ngày qua", week_list))
    if older_list:
        groups.append(("Cũ hơn", older_list))
    return groups


def save_session(
    record: Dict[str, Any],
    *,
    user_key: str = "default",
    db_path: Path | None = None,
    sessions_dir: Path | None = None,
) -> Dict[str, Any]:
    """Lưu toàn bộ phiên vào SQLite nguyên tử, tự loại trùng tin nhắn liên tiếp giống hệt nhau."""
    u_key = storage._sanitize_user_key(user_key)
    sid = str(record.get("id") or uuid.uuid4().hex[:8])
    title = clean_session_title(str(record.get("title") or "Cuộc trò chuyện mới"))
    updated_at = str(record.get("updated_at") or _now_iso())
    raw_msgs = record.get("messages") if isinstance(record.get("messages"), list) else []

    deduped_msgs: List[Dict[str, Any]] = []
    seen_ids: set[str] = set()
    prev_hash = ""
    for idx, m in enumerate(raw_msgs):
        if not isinstance(m, dict):
            continue
        mid = str(m.get("id") or f"{sid}_{idx}")
        role = str(m.get("role") or "user")
        content = str(m.get("content") or "")
        th = _msg_turn_hash(role, content)
        if mid in seen_ids:
            continue
        # Chống ghi đúp tin nhắn giống hệt nhau ngay liền kề
        if prev_hash and th == prev_hash and role == (deduped_msgs[-1]["role"] if deduped_msgs else ""):
            continue
        seen_ids.add(mid)
        prev_hash = th
        clean_m = dict(m)
        clean_m["id"] = mid
        deduped_msgs.append(clean_m)

    with _DB_LOCK:
        with _connect(db_path) as conn:
            existing_row = conn.execute(
                "SELECT created_at, COALESCE(pinned, 0) AS pinned FROM chat_sessions WHERE user_key = ? AND session_id = ?",
                (u_key, sid),
            ).fetchone()
            created_at = str(existing_row["created_at"]) if existing_row else updated_at
            is_pinned = (
                bool(record["pinned"])
                if "pinned" in record
                else (bool(existing_row["pinned"]) if existing_row else False)
            )
            conn.execute(
                """
                INSERT OR REPLACE INTO chat_sessions (session_id, user_key, title, pinned, created_at, updated_at)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (sid, u_key, title, 1 if is_pinned else 0, created_at, updated_at),
            )
            conn.execute(
                "DELETE FROM chat_messages WHERE user_key = ? AND session_id = ?",
                (u_key, sid),
            )
            for seq, m in enumerate(deduped_msgs):
                role = str(m.get("role") or "user")
                content = str(m.get("content") or "")
                model_used = str(m.get("model_used") or "")
                provider_used = str(m.get("provider_used") or _extract_provider_from_model(model_used))
                extra = {
                    k: v
                    for k, v in m.items()
                    if k not in ("id", "role", "content", "model_used", "provider_used")
                }
                conn.execute(
                    """
                    INSERT INTO chat_messages
                    (id, session_id, user_key, seq, role, content, model_used, provider_used, turn_hash, meta_json, created_at)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        str(m["id"]),
                        sid,
                        u_key,
                        seq,
                        role,
                        content,
                        model_used,
                        provider_used,
                        _msg_turn_hash(role, content),
                        json.dumps(extra, ensure_ascii=False),
                        updated_at,
                    ),
                )
            conn.commit()

    clean_record = {
        "id": sid,
        "title": title,
        "pinned": is_pinned,
        "updated_at": updated_at,
        "messages": deduped_msgs,
    }
    _mirror_session_json(clean_record, u_key, sessions_dir=sessions_dir)
    return clean_record


def append_message(
    session_id: str,
    message: Dict[str, Any],
    *,
    user_key: str = "default",
    session_title: Optional[str] = None,
    db_path: Path | None = None,
    sessions_dir: Path | None = None,
) -> Dict[str, Any]:
    """Thêm 1 tin nhắn vào phiên dùng chung trong SQLite, đảm bảo không trùng."""
    u_key = storage._sanitize_user_key(user_key)
    sessions = list_sessions(user_key=u_key, db_path=db_path, sessions_dir=sessions_dir)
    target = next((s for s in sessions if s["id"] == session_id), None)
    if target is None:
        target = create_session(
            title=session_title or "Cuộc trò chuyện mới",
            user_key=u_key,
            session_id=session_id,
            db_path=db_path,
            sessions_dir=sessions_dir,
        )
    if session_title:
        target["title"] = session_title
    msg = dict(message)
    msg.setdefault("id", uuid.uuid4().hex[:8])
    target["messages"].append(msg)
    target["updated_at"] = _now_iso()
    return save_session(target, user_key=u_key, db_path=db_path, sessions_dir=sessions_dir)


def get_session_messages(
    session_id: str,
    *,
    user_key: str = "default",
    limit: int = 16,
    db_path: Path | None = None,
) -> List[Dict[str, Any]]:
    """Lấy lịch sử chuẩn hóa từ SQLite cho bất kỳ model nào trước lượt gọi."""
    u_key = storage._sanitize_user_key(user_key)
    with _DB_LOCK:
        with _connect(db_path) as conn:
            rows = conn.execute(
                """
                SELECT id, role, content, model_used, provider_used, meta_json
                FROM chat_messages
                WHERE user_key = ? AND session_id = ?
                ORDER BY seq ASC
                """,
                (u_key, session_id),
            ).fetchall()
    msgs = [_serialize_message_row(r) for r in rows]
    return msgs[-limit:] if limit > 0 else msgs


def delete_session(
    session_id: str,
    *,
    user_key: str = "default",
    db_path: Path | None = None,
    sessions_dir: Path | None = None,
) -> None:
    u_key = storage._sanitize_user_key(user_key)
    with _DB_LOCK:
        with _connect(db_path) as conn:
            conn.execute(
                "DELETE FROM chat_sessions WHERE user_key = ? AND session_id = ?",
                (u_key, session_id),
            )
            conn.commit()
    if u_key == "default":
        s_dir = sessions_dir or config.SESSIONS_DIR
        safe_id = "".join(ch for ch in (session_id or "") if ch.isalnum() or ch in ("-", "_"))
        if safe_id:
            target = (s_dir / f"{safe_id}.json").resolve()
            if target.parent == s_dir.resolve() and target.exists():
                try:
                    target.unlink()
                except OSError:
                    pass


def search_messages(
    query: str,
    *,
    user_key: str = "default",
    limit: int = 12,
    db_path: Path | None = None,
) -> List[Dict[str, Any]]:
    """Tìm nhanh tin nhắn trong SQLite theo user_key."""
    u_key = storage._sanitize_user_key(user_key)
    q = (query or "").strip()
    if not q:
        return []
    like_pat = f"%{q}%"
    with _DB_LOCK:
        with _connect(db_path) as conn:
            rows = conn.execute(
                """
                SELECT m.session_id, s.title AS session_title, s.updated_at,
                       m.seq, m.role, m.content, m.model_used
                FROM chat_messages m
                JOIN chat_sessions s
                  ON m.user_key = s.user_key AND m.session_id = s.session_id
                WHERE m.user_key = ? AND m.content LIKE ?
                ORDER BY s.updated_at DESC, m.seq DESC
                LIMIT ?
                """,
                (u_key, like_pat, max(1, limit)),
            ).fetchall()
    return [dict(r) for r in rows]


def log_event(
    *,
    level: str = "INFO",
    category: str = "system",
    message: str,
    user_key: str = "default",
    session_id: str = "",
    provider: str = "",
    model: str = "",
    meta: Optional[Dict[str, Any]] = None,
    db_path: Path | None = None,
) -> None:
    """Ghi nhật ký hệ thống/lỗi/chuyển model an toàn (tự che bí mật)."""
    u_key = storage._sanitize_user_key(user_key)
    secrets = config.all_configured_secrets()
    safe_msg = redact_secrets(message, secrets)[:1500]
    safe_meta_str = redact_secrets(json.dumps(meta or {}, ensure_ascii=False), secrets)[:2000]
    now = _now_iso()

    with _DB_LOCK:
        try:
            with _connect(db_path) as conn:
                conn.execute(
                    """
                    INSERT INTO event_logs (user_key, session_id, level, category, provider, model, message, meta_json, created_at)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (u_key, session_id, level.upper(), category, provider, model, safe_msg, safe_meta_str, now),
                )
                conn.commit()
        except Exception:
            pass
        try:
            EVENT_LOG_FILE.parent.mkdir(parents=True, exist_ok=True)
            line = f"{now} | {level.upper()} | {category} | user={u_key} | {provider}:{model} | {safe_msg}\n"
            with EVENT_LOG_FILE.open("a", encoding="utf-8") as fh:
                fh.write(line)
        except OSError:
            pass


def list_recent_events(
    *,
    user_key: str = "default",
    limit: int = 50,
    level: Optional[str] = None,
    db_path: Path | None = None,
) -> List[Dict[str, Any]]:
    u_key = storage._sanitize_user_key(user_key)
    with _DB_LOCK:
        with _connect(db_path) as conn:
            if level:
                rows = conn.execute(
                    """
                    SELECT id, session_id, level, category, provider, model, message, created_at
                    FROM event_logs
                    WHERE user_key = ? AND level = ?
                    ORDER BY id DESC
                    LIMIT ?
                    """,
                    (u_key, level.upper(), max(1, limit)),
                ).fetchall()
            else:
                rows = conn.execute(
                    """
                    SELECT id, session_id, level, category, provider, model, message, created_at
                    FROM event_logs
                    WHERE user_key = ?
                    ORDER BY id DESC
                    LIMIT ?
                    """,
                    (u_key, max(1, limit)),
                ).fetchall()
    return [dict(r) for r in rows]


_BACKUP_TARGETS: tuple[str, ...] = (
    "vtus_shared.db",
    "memory.db",
    "knowledge.db",
    "learning.db",
    "tasks.db",
    "interests.db",
    "profile.json",
    "long_term_memory.json",
    "model_registry.json",
    "router_metrics.json",
)


def _checkpoint_sqlite(db_file: Path) -> None:
    if not db_file.is_file():
        return
    try:
        conn = sqlite3.connect(str(db_file))
        try:
            conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")
        finally:
            conn.close()
    except Exception:
        pass


def export_backup_zip(data_dir: Path | None = None) -> bytes:
    """Đóng gói toàn bộ dữ liệu SQLite (lịch sử, trí nhớ, RAG, học tập, cấu hình) thành file ZIP dự phòng."""
    base = (data_dir or config.DATA_DIR).resolve()
    buf = io.BytesIO()
    with _DB_LOCK:
        for name in _BACKUP_TARGETS:
            if name.endswith(".db"):
                _checkpoint_sqlite(base / name)
        manifest = {
            "app": "VTUS AI",
            "created_at": _now_iso(),
            "files": [],
        }
        with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            for name in _BACKUP_TARGETS:
                fpath = base / name
                if fpath.is_file():
                    zf.write(fpath, arcname=name)
                    manifest["files"].append(name)
            # Đính kèm thư mục assistants/ (trợ lý cá nhân) nếu có
            ast_dir = base / "assistants"
            if ast_dir.is_dir():
                for af in sorted(ast_dir.glob("*.json")):
                    arc = f"assistants/{af.name}"
                    zf.write(af, arcname=arc)
                    manifest["files"].append(arc)
            zf.writestr("manifest.json", json.dumps(manifest, ensure_ascii=False, indent=2))
    return buf.getvalue()


def restore_backup_zip(raw_zip: bytes, data_dir: Path | None = None) -> Dict[str, Any]:
    """Phục hồi dữ liệu từ file ZIP sao lưu (kiểm tra an toàn tên file, chống path traversal)."""
    if not raw_zip:
        return {"ok": False, "restored": [], "error": "Tệp sao lưu rỗng."}
    base = (data_dir or config.DATA_DIR).resolve()
    base.mkdir(parents=True, exist_ok=True)
    allowed = set(_BACKUP_TARGETS)
    restored: List[str] = []

    try:
        with _DB_LOCK:
            with zipfile.ZipFile(io.BytesIO(raw_zip), "r") as zf:
                for member in zf.infolist():
                    raw_name = member.filename.replace("\\", "/")
                    if raw_name.startswith("assistants/") and raw_name.endswith(".json") and raw_name.count("/") == 1:
                        af_name = Path(raw_name).name
                        if not af_name or ".." in af_name:
                            continue
                        target_dir = (base / "assistants").resolve()
                        target_dir.mkdir(parents=True, exist_ok=True)
                        target = (target_dir / af_name).resolve()
                        if target.parent != target_dir:
                            continue
                        target.write_bytes(zf.read(member.filename))
                        restored.append(raw_name)
                        continue
                    clean_name = Path(member.filename).name
                    if member.filename != clean_name or clean_name not in allowed:
                        continue
                    target = (base / clean_name).resolve()
                    if target.parent != base:
                        continue
                    data = zf.read(member.filename)
                    # Xóa file WAL/SHM cũ trước khi ghi đè .db
                    if clean_name.endswith(".db"):
                        for suffix in ("-wal", "-shm"):
                            wal_p = base / f"{clean_name}{suffix}"
                            if wal_p.exists():
                                try:
                                    wal_p.unlink()
                                except OSError:
                                    pass
                    tmp = target.with_suffix(target.suffix + ".restore.tmp")
                    tmp.write_bytes(data)
                    tmp.replace(target)
                    restored.append(clean_name)
        if not restored:
            return {"ok": False, "restored": [], "error": "Không tìm thấy tệp dữ liệu VTUS AI hợp lệ trong bản sao lưu."}
        return {"ok": True, "restored": restored, "error": None}
    except zipfile.BadZipFile:
        return {"ok": False, "restored": [], "error": "File tải lên không phải định dạng ZIP hợp lệ."}
    except Exception as exc:
        return {"ok": False, "restored": restored, "error": redact_secrets(str(exc))}
