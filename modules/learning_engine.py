from __future__ import annotations

"""
modules/learning_engine.py
Hệ thống Học tập có kiểm soát & Tự đánh giá cho VTUS AI (Giai đoạn 5):
- Ghi nhận phản hồi (thumbs up / thumbs down + lý do) vào SQLite (data/learning.db)
- Phân tích lỗi thường gặp từ phản hồi âm và nhật ký hệ thống
- Tạo bài học kinh nghiệm & đề xuất cải tiến (prompt, routing, workflow) ở trạng thái chờ duyệt ('pending')
- CHỈ áp dụng các bài học đã được người dùng/quản trị duyệt ('approved')
- Tuyệt đối KHÔNG tự sửa mã nguồn, KHÔNG tự thay đổi trọng số hay huấn luyện lại mô hình.
"""

from contextlib import contextmanager
from datetime import datetime
import hashlib
import json
from pathlib import Path
import sqlite3
import threading
import time
from typing import Any, Dict, Iterator, List, Optional

from modules import config, shared_store, storage
from modules.security import redact_secrets

LEARNING_DB = config.DATA_DIR / "learning.db"
_DB_LOCK = threading.RLock()


@contextmanager
def _connect(db_path: Path | None = None) -> Iterator[sqlite3.Connection]:
    target = db_path or LEARNING_DB
    target.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(target), check_same_thread=False)
    try:
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS feedback_events (
                id TEXT PRIMARY KEY,
                user_key TEXT NOT NULL,
                session_id TEXT NOT NULL DEFAULT '',
                message_id TEXT NOT NULL,
                rating INTEGER NOT NULL,
                reason TEXT NOT NULL DEFAULT '',
                user_query TEXT NOT NULL DEFAULT '',
                reply_preview TEXT NOT NULL DEFAULT '',
                model_used TEXT NOT NULL DEFAULT '',
                task_type TEXT NOT NULL DEFAULT '',
                reasoning_mode TEXT NOT NULL DEFAULT '',
                search_used INTEGER NOT NULL DEFAULT 0,
                self_eval_score INTEGER NOT NULL DEFAULT 100,
                created_at TEXT NOT NULL
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS learned_lessons (
                id TEXT PRIMARY KEY,
                user_key TEXT NOT NULL,
                category TEXT NOT NULL,
                title TEXT NOT NULL,
                lesson_text TEXT NOT NULL,
                evidence_count INTEGER NOT NULL DEFAULT 1,
                status TEXT NOT NULL DEFAULT 'pending',
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS improvement_proposals (
                id TEXT PRIMARY KEY,
                user_key TEXT NOT NULL,
                target TEXT NOT NULL,
                summary TEXT NOT NULL,
                rationale TEXT NOT NULL,
                status TEXT NOT NULL DEFAULT 'pending',
                created_at TEXT NOT NULL
            )
            """
        )
        conn.execute("CREATE INDEX IF NOT EXISTS idx_fb_user ON feedback_events(user_key, created_at DESC)")
        conn.execute("CREATE INDEX IF NOT EXISTS idx_ll_user_status ON learned_lessons(user_key, status)")
        conn.commit()
        yield conn
    finally:
        conn.close()


def _now_iso() -> str:
    return datetime.now().isoformat(timespec="seconds")


def record_feedback(
    *,
    message_id: str,
    rating: int,
    user_key: str = "default",
    session_id: str = "",
    reason: str = "",
    user_query: str = "",
    reply_preview: str = "",
    model_used: str = "",
    task_type: str = "",
    reasoning_mode: str = "",
    search_used: bool = False,
    self_eval_score: int = 100,
    db_path: Path | None = None,
) -> Dict[str, Any]:
    """Lưu đánh giá của người dùng (1 = tốt, -1 = chưa tốt), cập nhật nếu đánh giá lại cùng message_id."""
    u_key = storage._sanitize_user_key(user_key)
    norm_rating = 1 if int(rating) > 0 else -1
    secrets = config.all_configured_secrets()
    fid = hashlib.sha1(f"{u_key}:{message_id}".encode("utf-8")).hexdigest()[:12]
    now = _now_iso()

    with _DB_LOCK:
        with _connect(db_path) as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO feedback_events
                (id, user_key, session_id, message_id, rating, reason, user_query, reply_preview,
                 model_used, task_type, reasoning_mode, search_used, self_eval_score, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    fid,
                    u_key,
                    session_id,
                    message_id,
                    norm_rating,
                    redact_secrets(reason, secrets)[:400],
                    redact_secrets(user_query, secrets)[:600],
                    redact_secrets(reply_preview, secrets)[:600],
                    model_used[:120],
                    task_type[:60],
                    reasoning_mode[:40],
                    1 if search_used else 0,
                    max(0, min(100, int(self_eval_score))),
                    now,
                ),
            )
            conn.commit()

    if norm_rating < 0:
        shared_store.log_event(
            level="WARN",
            category="negative_feedback",
            model=model_used,
            user_key=u_key,
            session_id=session_id,
            message=f"Phản hồi chưa hài lòng cho '{task_type or 'general'}': {(reason or user_query)[:140]}",
        )
    return {"ok": True, "id": fid, "rating": norm_rating}


def list_feedback(
    *,
    user_key: str = "default",
    limit: int = 50,
    only_negative: bool = False,
    db_path: Path | None = None,
) -> List[Dict[str, Any]]:
    u_key = storage._sanitize_user_key(user_key)
    with _DB_LOCK:
        with _connect(db_path) as conn:
            if only_negative:
                rows = conn.execute(
                    "SELECT * FROM feedback_events WHERE user_key = ? AND rating < 0 ORDER BY created_at DESC LIMIT ?",
                    (u_key, max(1, limit)),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM feedback_events WHERE user_key = ? ORDER BY created_at DESC LIMIT ?",
                    (u_key, max(1, limit)),
                ).fetchall()
    return [dict(r) for r in rows]


def get_feedback_stats(user_key: str = "default", db_path: Path | None = None) -> Dict[str, Any]:
    u_key = storage._sanitize_user_key(user_key)
    with _DB_LOCK:
        with _connect(db_path) as conn:
            rows = conn.execute(
                "SELECT rating, model_used, task_type, search_used FROM feedback_events WHERE user_key = ?",
                (u_key,),
            ).fetchall()
    total = len(rows)
    pos = sum(1 for r in rows if int(r["rating"]) > 0)
    neg = sum(1 for r in rows if int(r["rating"]) < 0)
    sat_rate = round((pos / total) * 100.0, 1) if total else 100.0
    return {
        "total": total,
        "positive": pos,
        "negative": neg,
        "satisfaction_rate": sat_rate,
    }


def add_lesson(
    *,
    title: str,
    lesson_text: str,
    category: str = "prompt",
    user_key: str = "default",
    status: str = "pending",
    db_path: Path | None = None,
) -> Dict[str, Any]:
    """Thêm bài học kinh nghiệm (mặc định ở trạng thái 'pending' chờ kiểm duyệt)."""
    u_key = storage._sanitize_user_key(user_key)
    clean_title = (title or "").strip()[:120]
    clean_body = (lesson_text or "").strip()[:600]
    if not clean_title or not clean_body:
        return {"ok": False, "error": "Tiêu đề hoặc nội dung bài học trống."}
    eff_cat = category if category in ("prompt", "routing", "workflow", "error_pattern") else "prompt"
    eff_status = status if status in ("pending", "approved", "rejected") else "pending"
    lid = hashlib.sha1(f"{u_key}:{eff_cat}:{clean_title.lower()}".encode("utf-8")).hexdigest()[:12]
    now = _now_iso()

    with _DB_LOCK:
        with _connect(db_path) as conn:
            existing = conn.execute(
                "SELECT evidence_count, status FROM learned_lessons WHERE id = ? AND user_key = ?",
                (lid, u_key),
            ).fetchone()
            if existing is not None:
                conn.execute(
                    """
                    UPDATE learned_lessons
                    SET lesson_text = ?, evidence_count = evidence_count + 1, updated_at = ?
                    WHERE id = ? AND user_key = ?
                    """,
                    (clean_body, now, lid, u_key),
                )
            else:
                conn.execute(
                    """
                    INSERT INTO learned_lessons
                    (id, user_key, category, title, lesson_text, evidence_count, status, created_at, updated_at)
                    VALUES (?, ?, ?, ?, ?, 1, ?, ?, ?)
                    """,
                    (lid, u_key, eff_cat, clean_title, clean_body, eff_status, now, now),
                )
            conn.commit()
    return {"ok": True, "id": lid, "status": existing["status"] if existing else eff_status}


def list_lessons(
    *,
    user_key: str = "default",
    status: Optional[str] = None,
    db_path: Path | None = None,
) -> List[Dict[str, Any]]:
    u_key = storage._sanitize_user_key(user_key)
    with _DB_LOCK:
        with _connect(db_path) as conn:
            if status in ("pending", "approved", "rejected"):
                rows = conn.execute(
                    "SELECT * FROM learned_lessons WHERE user_key = ? AND status = ? ORDER BY updated_at DESC",
                    (u_key, status),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM learned_lessons WHERE user_key = ? ORDER BY updated_at DESC",
                    (u_key,),
                ).fetchall()
    return [dict(r) for r in rows]


def set_lesson_status(
    lesson_id: str,
    status: str,
    *,
    user_key: str = "default",
    db_path: Path | None = None,
) -> bool:
    if status not in ("pending", "approved", "rejected"):
        return False
    u_key = storage._sanitize_user_key(user_key)
    with _DB_LOCK:
        with _connect(db_path) as conn:
            cur = conn.execute(
                "UPDATE learned_lessons SET status = ?, updated_at = ? WHERE id = ? AND user_key = ?",
                (status, _now_iso(), lesson_id, u_key),
            )
            conn.commit()
            return cur.rowcount > 0


def delete_lesson(lesson_id: str, *, user_key: str = "default", db_path: Path | None = None) -> bool:
    u_key = storage._sanitize_user_key(user_key)
    with _DB_LOCK:
        with _connect(db_path) as conn:
            cur = conn.execute("DELETE FROM learned_lessons WHERE id = ? AND user_key = ?", (lesson_id, u_key))
            conn.commit()
            return cur.rowcount > 0


def get_approved_behavioral_hints(
    user_key: str = "default",
    *,
    limit: int = 5,
    db_path: Path | None = None,
) -> str:
    """Chỉ trả về các kinh nghiệm đã được kiểm duyệt ('approved') để đưa vào prompt hệ thống."""
    approved = list_lessons(user_key=user_key, status="approved", db_path=db_path)[:limit]
    if not approved:
        return ""
    lines = [f"- [{item['category']}] {item['lesson_text']}" for item in approved]
    return "Kinh nghiệm phản hồi đã được kiểm duyệt:\n" + "\n".join(lines)


def analyze_and_propose_improvements(
    user_key: str = "default",
    *,
    db_path: Path | None = None,
    shared_db_path: Path | None = None,
) -> List[Dict[str, Any]]:
    """
    Phân tích phản hồi chưa tốt & log lỗi để sinh đề xuất cải tiến ở trạng thái chờ duyệt ('pending').
    """
    u_key = storage._sanitize_user_key(user_key)
    neg_fb = list_feedback(user_key=u_key, limit=40, only_negative=True, db_path=db_path)
    events = shared_store.list_recent_events(user_key=u_key, limit=50, db_path=shared_db_path)

    proposals_to_save: List[tuple[str, str, str]] = []

    # 1) Thống kê model bị phản hồi chưa tốt nhiều nhất
    bad_by_model: Dict[str, int] = {}
    bad_by_task: Dict[str, int] = {}
    search_neg = 0
    for fb in neg_fb:
        m = str(fb.get("model_used") or "").strip()
        t = str(fb.get("task_type") or "").strip()
        if m:
            bad_by_model[m] = bad_by_model.get(m, 0) + 1
        if t:
            bad_by_task[t] = bad_by_task.get(t, 0) + 1
        if fb.get("search_used"):
            search_neg += 1

    for model_name, cnt in bad_by_model.items():
        if cnt >= 2:
            proposals_to_save.append(
                (
                    "routing",
                    f"Giảm mức ưu tiên model {model_name}",
                    f"Có {cnt} lượt đánh giá chưa hài lòng khi dùng {model_name}; nên ưu tiên model thay thế cho tác vụ tương ứng.",
                )
            )
    if search_neg >= 2:
        proposals_to_save.append(
            (
                "workflow",
                "Siết bộ lọc kích hoạt tìm kiếm Internet",
                f"Có {search_neg} lượt đánh giá âm liên quan tới tìm kiếm web; kiểm tra ngưỡng kích hoạt tìm kiếm và lọc nguồn.",
            )
        )
    for t_type, cnt in bad_by_task.items():
        if cnt >= 2:
            proposals_to_save.append(
                (
                    "prompt",
                    f"Tinh chỉnh hướng dẫn cho nhóm tác vụ '{t_type}'",
                    f"Tác vụ '{t_type}' có {cnt} phản hồi chưa đạt; đề xuất bổ sung tiêu chí kiểm tra đầu ra rõ hơn.",
                )
            )

    failover_cnt = sum(1 for ev in events if ev.get("category") == "model_failover")
    if failover_cnt >= 3:
        proposals_to_save.append(
            (
                "routing",
                "Tăng thời gian cooldown hoặc đổi model mặc định",
                f"Ghi nhận {failover_cnt} sự kiện chuyển model dự phòng gần đây; kiểm tra quota/model bị 429.",
            )
        )

    now = _now_iso()
    with _DB_LOCK:
        with _connect(db_path) as conn:
            for target, summary, rationale in proposals_to_save:
                pid = hashlib.sha1(f"{u_key}:{target}:{summary}".encode("utf-8")).hexdigest()[:12]
                conn.execute(
                    """
                    INSERT OR IGNORE INTO improvement_proposals
                    (id, user_key, target, summary, rationale, status, created_at)
                    VALUES (?, ?, ?, ?, ?, 'pending', ?)
                    """,
                    (pid, u_key, target, summary, rationale, now),
                )
            conn.commit()
            rows = conn.execute(
                "SELECT * FROM improvement_proposals WHERE user_key = ? ORDER BY created_at DESC LIMIT 30",
                (u_key,),
            ).fetchall()
    return [dict(r) for r in rows]


def list_proposals(
    *,
    user_key: str = "default",
    status: Optional[str] = None,
    db_path: Path | None = None,
) -> List[Dict[str, Any]]:
    u_key = storage._sanitize_user_key(user_key)
    with _DB_LOCK:
        with _connect(db_path) as conn:
            if status in ("pending", "approved", "rejected"):
                rows = conn.execute(
                    "SELECT * FROM improvement_proposals WHERE user_key = ? AND status = ? ORDER BY created_at DESC LIMIT 30",
                    (u_key, status),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM improvement_proposals WHERE user_key = ? ORDER BY created_at DESC LIMIT 30",
                    (u_key,),
                ).fetchall()
    return [dict(r) for r in rows]


def set_proposal_status(
    proposal_id: str,
    status: str,
    *,
    user_key: str = "default",
    db_path: Path | None = None,
) -> bool:
    if status not in ("pending", "approved", "rejected"):
        return False
    u_key = storage._sanitize_user_key(user_key)
    with _DB_LOCK:
        with _connect(db_path) as conn:
            cur = conn.execute(
                "UPDATE improvement_proposals SET status = ? WHERE id = ? AND user_key = ?",
                (status, proposal_id, u_key),
            )
            conn.commit()
            return cur.rowcount > 0
