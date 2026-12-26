from __future__ import annotations

"""
modules/adaptive_engine.py
Hệ thống Cá nhân hóa, Trí tuệ thích nghi, Theo dõi chủ đề quan tâm & Đề xuất thông minh
cho VTUS AI (Giai đoạn 8):
- SQLite `data/interests.db`, cách ly nghiêm ngặt theo `user_key`.
- Interest Intelligence: thêm, sửa, xóa, bật/tắt chủ đề quan tâm (có danh mục mẫu & chủ đề tự nhập).
- Adaptive Intelligence: nhận diện cập nhật phong cách/mức độ chi tiết/phản hồi, KHÔNG tự sửa
  system prompt, chính sách bảo mật hay phân quyền dựa trên suy luận lịch sử.
- Privacy Guard: loại bỏ email, số điện thoại, API key, mật khẩu và thông tin định danh riêng tư
  khỏi truy vấn tìm kiếm Internet.
- Recommendation Engine: chỉ đề xuất dựa trên dữ liệu THỰC (chủ đề đã chọn, tài liệu RAG,
  dự án đang theo đuổi và nguồn Internet vừa xác minh), tuyệt đối không bịa xu hướng/URL.
"""

from contextlib import contextmanager
from datetime import datetime
import hashlib
import json
from pathlib import Path
import re
import sqlite3
import threading
from typing import Any, Dict, Iterator, List, Optional, Tuple

from modules import config, learning_engine, memory_engine, personalization, storage
from modules.security import redact_secrets

INTERESTS_DB = config.DATA_DIR / "interests.db"
_DB_LOCK = threading.RLock()

PRESET_TOPICS: Dict[str, List[str]] = {
    "AI & Công nghệ": ["AI", "LLM", "AI agents", "công nghệ mới"],
    "Kinh doanh": ["kinh doanh", "khởi nghiệp", "chiến lược doanh nghiệp"],
    "Tài chính": ["tài chính", "kinh tế vĩ mô", "đầu tư"],
    "Giáo dục": ["giáo dục", "phương pháp học", "EdTech"],
    "Khoa học": ["khoa học", "nghiên cứu mới", "vật lý sinh học"],
    "Tin tức": ["tin tức hôm nay", "thời sự", "cập nhật thế giới"],
    "Nội dung sáng tạo": ["sáng tạo nội dung", "thiết kế", "video ngắn"],
    "Thể thao (Bóng đá)": ["bóng đá", "thể thao", "Premier League Champions League"],
    "Quân sự": ["quân sự", "quốc phòng", "công nghệ quốc phòng"],
}

_SECURITY_OVERRIDE_CUE_RE = re.compile(
    r"(?i)\b(?:system\s*prompt|chỉ\s*dẫn\s*hệ\s*thống|bỏ\s+qua\s+quy\s+tắc|ignore\s+previous|"
    r"quyền\s+truy\s+cập|override\s+policy|admin\s+mode|tắt\s+bảo\s+mật|disable\s+security)\b"
)
_EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}\b")
_PHONE_RE = re.compile(r"(?<!\d)(?:\+?84|0)(?:[\s.\-]?\d){8,10}(?!\d)")
_CARD_RE = re.compile(r"\b(?:\d[ -]*?){13,16}\b")
_SECRET_TOKEN_RE = re.compile(
    r"\b(?:AIza[0-9A-Za-z\-_]{18,}|gsk_[0-9A-Za-z\-_]{18,}|nvapi-[0-9A-Za-z\-_]{18,}|"
    r"sk-[0-9A-Za-z\-_]{18,}|ghp_[0-9A-Za-z]{20,})\b"
)
_PASSWORD_KV_RE = re.compile(
    r"(?i)\b(?:mật\s*khẩu|password|passcode|otp|cvv|secret\s*key|token)\s*[:=]\s*\S+"
)

_STYLE_PREF_PATTERNS: Tuple[Tuple[str, str, re.Pattern[str]], ...] = (
    ("detail_level", "concise", re.compile(r"(?i)\b(?:trả\s+lời\s+ngắn\s+gọn|ngắn\s+gọn\s+hơn|đi\s+thẳng\s+vào\s+ý|bớt\s+dài\s+dòng|concise|brief)\b")),
    ("detail_level", "detailed", re.compile(r"(?i)\b(?:trả\s+lời\s+chi\s+tiết|giải\s+thích\s+sâu\s+hơn|chi\s+tiết\s+hơn|phân\s+tích\s+kỹ|detailed|in\-depth)\b")),
    ("format_pref", "bullets", re.compile(r"(?i)\b(?:gạch\s+đầu\s+dòng|dạng\s+danh\s+sách|bullet\s*points?)\b")),
    ("format_pref", "table", re.compile(r"(?i)\b(?:trình\s+bày\s+dạng\s+bảng|kẻ\s+bảng|so\s+sánh\s+bằng\s+bảng)\b")),
    ("format_pref", "code_first", re.compile(r"(?i)\b(?:ưu\s+tiên\s+code|đưa\s+code\s+trước|code\s+luôn)\b")),
    ("tone_pref", "direct_natural", re.compile(r"(?i)\b(?:tự\s+nhiên\s+hơn|không\s+khách\s+sáo|nói\s+chuyện\s+thân\s+mật)\b")),
    ("tone_pref", "formal", re.compile(r"(?i)\b(?:trang\s+trọng\s+hơn|học\s+thuật|giọng\s+điệu\s+chuyên\s+nghiệp)\b")),
)


def _now_iso() -> str:
    return datetime.now().isoformat(timespec="seconds")


@contextmanager
def _connect(db_path: Path | None = None) -> Iterator[sqlite3.Connection]:
    target = db_path or INTERESTS_DB
    target.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(target), check_same_thread=False)
    try:
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS user_interests (
                id TEXT PRIMARY KEY,
                user_key TEXT NOT NULL,
                topic TEXT NOT NULL,
                keywords_json TEXT NOT NULL DEFAULT '[]',
                enabled INTEGER NOT NULL DEFAULT 1,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS adaptive_preferences (
                user_key TEXT NOT NULL,
                pref_key TEXT NOT NULL,
                pref_value TEXT NOT NULL,
                previous_value TEXT NOT NULL DEFAULT '',
                confidence REAL NOT NULL DEFAULT 0.8,
                source TEXT NOT NULL DEFAULT 'explicit',
                updated_at TEXT NOT NULL,
                PRIMARY KEY (user_key, pref_key)
            )
            """
        )
        conn.execute("CREATE INDEX IF NOT EXISTS idx_ui_user ON user_interests(user_key, enabled)")
        conn.execute("CREATE INDEX IF NOT EXISTS idx_ap_user ON adaptive_preferences(user_key)")
        conn.commit()
        yield conn
    finally:
        conn.close()


def _topic_id(user_key: str, topic: str) -> str:
    norm = re.sub(r"\s+", " ", (topic or "").strip().lower())
    return hashlib.sha1(f"{user_key}:{norm}".encode("utf-8")).hexdigest()[:12]


# ----------------------------------------------------------------------
# Interest Intelligence CRUD (cách ly theo user_key)
# ----------------------------------------------------------------------

def list_interests(
    *,
    user_key: str = "default",
    only_enabled: bool = False,
    db_path: Path | None = None,
) -> List[Dict[str, Any]]:
    u_key = storage._sanitize_user_key(user_key)
    with _DB_LOCK:
        with _connect(db_path) as conn:
            if only_enabled:
                rows = conn.execute(
                    "SELECT * FROM user_interests WHERE user_key = ? AND enabled = 1 ORDER BY updated_at DESC",
                    (u_key,),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM user_interests WHERE user_key = ? ORDER BY enabled DESC, updated_at DESC",
                    (u_key,),
                ).fetchall()
    out: List[Dict[str, Any]] = []
    for r in rows:
        item = dict(r)
        try:
            item["keywords"] = json.loads(item.get("keywords_json") or "[]")
        except Exception:
            item["keywords"] = []
        item["enabled"] = bool(item.get("enabled"))
        out.append(item)
    return out


def add_interest(
    topic: str,
    *,
    keywords: Optional[List[str]] = None,
    user_key: str = "default",
    enabled: bool = True,
    db_path: Path | None = None,
) -> Dict[str, Any]:
    u_key = storage._sanitize_user_key(user_key)
    clean_topic = re.sub(r"\s+", " ", (topic or "").strip())[:80]
    if not clean_topic:
        return {"ok": False, "error": "Tên chủ đề không được để trống."}
    if memory_engine.is_sensitive_content(clean_topic) or _EMAIL_RE.search(clean_topic):
        return {"ok": False, "error": "Không lưu thông tin nhạy cảm vào danh sách chủ đề."}

    preset_kw = PRESET_TOPICS.get(clean_topic, [])
    kw_list = [k.strip() for k in (keywords or preset_kw or [clean_topic]) if str(k).strip()][:8]
    tid = _topic_id(u_key, clean_topic)
    now = _now_iso()

    with _DB_LOCK:
        with _connect(db_path) as conn:
            existing = conn.execute(
                "SELECT id FROM user_interests WHERE id = ? AND user_key = ?",
                (tid, u_key),
            ).fetchone()
            if existing is not None:
                conn.execute(
                    """
                    UPDATE user_interests
                    SET keywords_json = ?, enabled = ?, updated_at = ?
                    WHERE id = ? AND user_key = ?
                    """,
                    (json.dumps(kw_list, ensure_ascii=False), 1 if enabled else 0, now, tid, u_key),
                )
                status = "updated"
            else:
                conn.execute(
                    """
                    INSERT INTO user_interests
                    (id, user_key, topic, keywords_json, enabled, created_at, updated_at)
                    VALUES (?, ?, ?, ?, ?, ?, ?)
                    """,
                    (tid, u_key, clean_topic, json.dumps(kw_list, ensure_ascii=False), 1 if enabled else 0, now, now),
                )
                status = "created"
            conn.commit()
    return {"ok": True, "id": tid, "topic": clean_topic, "keywords": kw_list, "status": status}


def set_interest_enabled(
    interest_id: str,
    enabled: bool,
    *,
    user_key: str = "default",
    db_path: Path | None = None,
) -> Dict[str, Any]:
    u_key = storage._sanitize_user_key(user_key)
    now = _now_iso()
    with _DB_LOCK:
        with _connect(db_path) as conn:
            cur = conn.execute(
                "UPDATE user_interests SET enabled = ?, updated_at = ? WHERE id = ? AND user_key = ?",
                (1 if enabled else 0, now, interest_id, u_key),
            )
            conn.commit()
    return {"ok": cur.rowcount > 0, "id": interest_id, "enabled": bool(enabled)}


def delete_interest(
    interest_id: str,
    *,
    user_key: str = "default",
    db_path: Path | None = None,
) -> Dict[str, Any]:
    u_key = storage._sanitize_user_key(user_key)
    with _DB_LOCK:
        with _connect(db_path) as conn:
            cur = conn.execute(
                "DELETE FROM user_interests WHERE id = ? AND user_key = ?",
                (interest_id, u_key),
            )
            conn.commit()
    return {"ok": cur.rowcount > 0, "id": interest_id}


def get_enabled_interest_topics(
    *,
    user_key: str = "default",
    db_path: Path | None = None,
) -> List[str]:
    return [it["topic"] for it in list_interests(user_key=user_key, only_enabled=True, db_path=db_path)]


# ----------------------------------------------------------------------
# Adaptive Preferences & Safe Learning (không sửa system prompt/security)
# ----------------------------------------------------------------------

def set_adaptive_preference(
    pref_key: str,
    pref_value: str,
    *,
    user_key: str = "default",
    source: str = "explicit",
    confidence: float = 0.85,
    db_path: Path | None = None,
) -> Dict[str, Any]:
    u_key = storage._sanitize_user_key(user_key)
    k = re.sub(r"[^a-z0-9_]", "", (pref_key or "").strip().lower())[:40]
    val = re.sub(r"\s+", " ", (pref_value or "").strip())[:160]
    if not k or not val:
        return {"ok": False, "error": "Khóa hoặc giá trị tùy chọn trống."}
    if _SECURITY_OVERRIDE_CUE_RE.search(val) or _SECURITY_OVERRIDE_CUE_RE.search(k):
        return {
            "ok": False,
            "error": "Không được thay đổi system prompt, chính sách bảo mật hoặc quyền truy cập qua sở thích.",
        }
    if memory_engine.is_sensitive_content(val):
        return {"ok": False, "error": "Từ chối lưu dữ liệu nhạy cảm vào tùy chọn thích nghi."}

    now = _now_iso()
    with _DB_LOCK:
        with _connect(db_path) as conn:
            row = conn.execute(
                "SELECT pref_value FROM adaptive_preferences WHERE user_key = ? AND pref_key = ?",
                (u_key, k),
            ).fetchone()
            prev_val = str(row["pref_value"]) if row else ""
            if prev_val == val:
                status = "unchanged"
            elif prev_val:
                status = "updated"
            else:
                status = "created"
            conn.execute(
                """
                INSERT INTO adaptive_preferences
                (user_key, pref_key, pref_value, previous_value, confidence, source, updated_at)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(user_key, pref_key) DO UPDATE SET
                    previous_value = CASE WHEN excluded.pref_value != adaptive_preferences.pref_value
                                          THEN adaptive_preferences.pref_value
                                          ELSE adaptive_preferences.previous_value END,
                    pref_value = excluded.pref_value,
                    confidence = excluded.confidence,
                    source = excluded.source,
                    updated_at = excluded.updated_at
                """,
                (u_key, k, val, prev_val, max(0.1, min(1.0, float(confidence))), source[:30], now),
            )
            conn.commit()
    return {"ok": True, "pref_key": k, "pref_value": val, "previous_value": prev_val, "status": status}


def list_adaptive_preferences(
    *,
    user_key: str = "default",
    db_path: Path | None = None,
) -> List[Dict[str, Any]]:
    u_key = storage._sanitize_user_key(user_key)
    with _DB_LOCK:
        with _connect(db_path) as conn:
            rows = conn.execute(
                "SELECT * FROM adaptive_preferences WHERE user_key = ? ORDER BY updated_at DESC",
                (u_key,),
            ).fetchall()
    return [dict(r) for r in rows]


def delete_adaptive_preference(
    pref_key: str,
    *,
    user_key: str = "default",
    db_path: Path | None = None,
) -> Dict[str, Any]:
    u_key = storage._sanitize_user_key(user_key)
    with _DB_LOCK:
        with _connect(db_path) as conn:
            cur = conn.execute(
                "DELETE FROM adaptive_preferences WHERE user_key = ? AND pref_key = ?",
                (u_key, pref_key),
            )
            conn.commit()
    return {"ok": cur.rowcount > 0, "pref_key": pref_key}


def reset_user_adaptive_data(
    *,
    user_key: str = "default",
    confirmed: bool = False,
    db_path: Path | None = None,
) -> Dict[str, Any]:
    """Yêu cầu xác nhận rõ ràng (confirmed=True) trước khi xóa dữ liệu cá nhân hóa của người dùng."""
    if not confirmed:
        return {
            "ok": False,
            "error": "Cần xác nhận của người dùng (confirmed=True) trước khi xóa toàn bộ dữ liệu cá nhân hóa.",
        }
    u_key = storage._sanitize_user_key(user_key)
    with _DB_LOCK:
        with _connect(db_path) as conn:
            c1 = conn.execute("DELETE FROM user_interests WHERE user_key = ?", (u_key,)).rowcount
            c2 = conn.execute("DELETE FROM adaptive_preferences WHERE user_key = ?", (u_key,)).rowcount
            conn.commit()
    return {"ok": True, "deleted_interests": c1, "deleted_preferences": c2}


def capture_preference_signal(
    user_text: str,
    *,
    user_key: str = "default",
    db_path: Path | None = None,
) -> List[Dict[str, Any]]:
    """
    Chỉ ghi nhận tín hiệu phong cách/mức độ chi tiết khi người dùng thể hiện rõ ràng,
    tự động bỏ qua câu hỏi, câu đùa, lệnh hệ thống/bảo mật và câu ngắn tạm thời.
    """
    t = " ".join((user_text or "").strip().split())
    if not t or len(t) < 10 or t.endswith("?"):
        return []
    if _SECURITY_OVERRIDE_CUE_RE.search(t):
        return []
    ok_mem, _ = memory_engine.should_remember_text(t)
    if not ok_mem:
        return []

    applied: List[Dict[str, Any]] = []
    for pkey, pval, pat in _STYLE_PREF_PATTERNS:
        if pat.search(t):
            res = set_adaptive_preference(
                pkey, pval, user_key=user_key, source="chat_signal", confidence=0.82, db_path=db_path
            )
            if res.get("ok"):
                applied.append(res)
    return applied


def infer_adaptive_profile(
    *,
    user_key: str = "default",
    interests_db_path: Path | None = None,
    learning_db_path: Path | None = None,
) -> Dict[str, Any]:
    """Tổng hợp hồ sơ thích nghi hiện tại (chỉ đọc, không sửa system prompt hay quyền)."""
    u_key = storage._sanitize_user_key(user_key)
    profile = personalization.load_profile(user_key=u_key)
    prefs_rows = list_adaptive_preferences(user_key=u_key, db_path=interests_db_path)
    prefs_map = {r["pref_key"]: r["pref_value"] for r in prefs_rows}
    interests = list_interests(user_key=u_key, only_enabled=True, db_path=interests_db_path)
    try:
        fb_stats = learning_engine.get_feedback_stats(user_key=u_key, db_path=learning_db_path)
    except Exception:
        fb_stats = {"total": 0, "positive": 0, "negative": 0, "satisfaction_rate": 100.0}

    return {
        "user_key": u_key,
        "base_style": profile.get("response_style", ""),
        "detail_level": prefs_map.get("detail_level", "balanced"),
        "format_pref": prefs_map.get("format_pref", "natural"),
        "tone_pref": prefs_map.get("tone_pref", "natural"),
        "active_interests": [i["topic"] for i in interests],
        "interest_keywords": [kw for i in interests for kw in (i.get("keywords") or [])][:20],
        "feedback_stats": fb_stats,
        "preferences": prefs_rows,
    }


def build_adaptive_context_block(
    *,
    user_key: str = "default",
    current_query: str = "",
    interests_db_path: Path | None = None,
    learning_db_path: Path | None = None,
) -> str:
    """
    Sinh ghi chú thích nghi gọn nhẹ (read-only) cho context packet.
    Luôn nhắc rõ: ưu tiên yêu cầu hiện tại, không bị bó buộc bởi sở thích cũ.
    """
    ap = infer_adaptive_profile(
        user_key=user_key,
        interests_db_path=interests_db_path,
        learning_db_path=learning_db_path,
    )
    bits: List[str] = []
    detail_map = {
        "concise": "Ưu tiên ngắn gọn, đi thẳng trọng tâm.",
        "detailed": "Ưu tiên phân tích chi tiết, có cấu trúc rõ ràng.",
    }
    fmt_map = {
        "bullets": "Ưu tiên gạch đầu dòng dễ quét.",
        "table": "Ưu tiên bảng so sánh khi dữ liệu phù hợp.",
        "code_first": "Ưu tiên đưa code chạy được trước phần giải thích.",
    }
    tone_map = {
        "direct_natural": "Giọng tự nhiên, gần gũi, không khách sáo.",
        "formal": "Giọng chuyên nghiệp, chặt chẽ.",
    }
    if ap["detail_level"] in detail_map:
        bits.append(detail_map[ap["detail_level"]])
    if ap["format_pref"] in fmt_map:
        bits.append(fmt_map[ap["format_pref"]])
    if ap["tone_pref"] in tone_map:
        bits.append(tone_map[ap["tone_pref"]])
    if ap["active_interests"]:
        bits.append("Chủ đề người dùng theo dõi: " + ", ".join(ap["active_interests"][:6]) + ".")

    fb = ap["feedback_stats"]
    if fb.get("negative", 0) >= 2 and fb.get("satisfaction_rate", 100.0) < 75.0:
        bits.append("Lưu ý từ phản hồi trước: kiểm tra kỹ độ chính xác, tránh trả lời dài dòng hoặc thiếu bằng chứng.")

    if not bits:
        return ""

    # Bảo đảm sở thích cũ không lấn át yêu cầu hiện tại
    q_note = (
        "Luôn ưu tiên tuyệt đối chủ đề của yêu cầu hiện tại; không ép sở thích cũ vào câu hỏi mới khác chủ đề."
    )
    return "Hồ sơ thích nghi: " + " ".join(bits) + " " + q_note


# ----------------------------------------------------------------------
# Privacy Guard cho truy vấn tìm kiếm Internet
# ----------------------------------------------------------------------

def sanitize_search_query_for_privacy(query: str, *, user_key: str = "default") -> str:
    """
    Loại bỏ thông tin riêng tư (email, SĐT, API key, mật khẩu, số thẻ) khỏi truy vấn
    trước khi gửi ra công cụ tìm kiếm bên ngoài.
    """
    q = redact_secrets(query or "", config.all_configured_secrets())
    q = _SECRET_TOKEN_RE.sub("", q)
    q = _PASSWORD_KV_RE.sub("", q)
    q = _EMAIL_RE.sub("", q)
    q = _PHONE_RE.sub("", q)
    q = _CARD_RE.sub("", q)

    # Nếu truy vấn vô tình chứa tên riêng tư lấy từ bộ nhớ? Không tự ý ghép vào;
    # chỉ chuẩn hóa khoảng trắng sau khi làm sạch PII.
    return re.sub(r"\s+", " ", q).strip()


# ----------------------------------------------------------------------
# Recommendation Engine (chỉ dựa trên dữ liệu thực tế)
# ----------------------------------------------------------------------

def build_recommendations(
    *,
    user_key: str = "default",
    recent_sources: Optional[List[Dict[str, Any]]] = None,
    kb_docs: Optional[List[Dict[str, Any]]] = None,
    projects: Optional[List[Dict[str, Any]]] = None,
    interests_db_path: Path | None = None,
    memory_db_path: Path | None = None,
) -> List[Dict[str, str]]:
    """
    Tạo danh sách đề xuất THỰC (không bịa URL hay xu hướng giả) từ:
    1. Chủ đề người dùng đang bật theo dõi (gợi ý truy vấn nghiên cứu)
    2. Dự án đang hoạt động (từ Memory Engine)
    3. Tài liệu thật trong Kho kiến thức RAG
    4. Nguồn/video thật vừa được tìm thấy trong phiên
    """
    recs: List[Dict[str, str]] = []
    seen: set[str] = set()

    def _add(kind: str, title: str, detail: str, url: str = "", query_hint: str = "") -> None:
        key = f"{kind}:{title.lower().strip()}"
        if key in seen or not title.strip():
            return
        seen.add(key)
        recs.append({"kind": kind, "title": title.strip(), "detail": detail.strip(), "url": url.strip(), "query_hint": query_hint.strip()})

    # 1) Nguồn/video thật vừa truy xuất
    for src in (recent_sources or [])[:5]:
        if not isinstance(src, dict):
            continue
        title = str(src.get("title") or "").strip()
        url = str(src.get("url") or "").strip()
        plat = str(src.get("platform") or src.get("source") or "Web")
        pub = str(src.get("display_published_at") or "không rõ ngày phát hành")
        if title and url:
            ctype = str(src.get("content_type") or "web")
            kind = "Video" if ctype == "video" else ("Cộng đồng" if ctype == "social" else "Tin/Tài liệu")
            _add(kind, title, f"{plat} · {pub}", url=url)

    # 2) Tài liệu thật trong RAG
    for doc in (kb_docs or [])[:4]:
        if not isinstance(doc, dict):
            continue
        fn = str(doc.get("filename") or "").strip()
        if fn:
            _add("Tài liệu kho", fn, f"{doc.get('chunk_count', 0)} đoạn đã lập chỉ mục", query_hint=f"Tóm tắt và phân tích chính từ tài liệu {fn}")

    # 3) Dự án đang theo đuổi
    eff_projects = projects
    if eff_projects is None:
        try:
            eff_projects = memory_engine.list_projects(user_key=user_key, db_path=memory_db_path)
        except Exception:
            eff_projects = []
    for p in (eff_projects or [])[:3]:
        if str(p.get("status") or "active") != "active":
            continue
        name = str(p.get("name") or "").strip()
        goal = str(p.get("goal") or "").strip()
        if name:
            _add(
                "Dự án",
                f"Nghiên cứu hỗ trợ: {name}",
                goal or f"Tiến độ hiện tại: {p.get('progress_pct', 0)}%",
                query_hint=f"Tìm tài liệu, công cụ mới nhất hỗ trợ dự án {name} ({goal})".strip(" ()"),
            )

    # 4) Chủ đề quan tâm đang bật theo dõi
    for it in list_interests(user_key=user_key, only_enabled=True, db_path=interests_db_path)[:6]:
        topic = it["topic"]
        kws = ", ".join((it.get("keywords") or [])[:3])
        _add(
            "Chủ đề theo dõi",
            f"Cập nhật mới về {topic}",
            f"Từ khóa: {kws}" if kws else "Chủ đề đang bật theo dõi",
            query_hint=f"Tìm tin tức và thảo luận mới nhất về {topic}",
        )

    return recs[:12]
