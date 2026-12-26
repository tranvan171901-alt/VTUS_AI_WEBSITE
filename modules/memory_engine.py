from __future__ import annotations

"""
modules/memory_engine.py
Hệ thống Trí nhớ AI 5 tầng cho VTUS AI:
1. Working Memory: Ngữ cảnh cuộc hội thoại hiện tại (theo phiên)
2. Short-term Memory: Thông tin tạm thời có thời hạn (TTL)
3. Long-term Memory: Thông tin cá nhân/quy tắc người dùng cho phép ghi nhớ lâu dài
4. Project Memory: Dự án, mục tiêu và tiến độ công việc
5. Knowledge Memory: Tóm tắt/liên kết kiến thức từ tài liệu người dùng cung cấp

Hỗ trợ:
- Truy xuất lai theo ngữ nghĩa + từ khóa (Semantic + Lexical)
- Tìm lại nội dung hội thoại cũ trong data/sessions/*.json
- Phát hiện mâu thuẫn thông tin & cập nhật có kiểm soát
- Lọc không lưu nội dung nhạy cảm (API key, mật khẩu) hoặc tin nhắn vô nghĩa
- Phân quyền truy cập theo user_key.
"""

from contextlib import contextmanager
import hashlib
import json
from pathlib import Path
import re
import sqlite3
import threading
import time
from typing import Any, Dict, Iterator, List, Optional, Tuple

from modules import config, knowledge_engine, storage

MEMORY_DB = config.DATA_DIR / "memory.db"
_DB_LOCK = threading.RLock()

MEMORY_TIERS = ("working", "short_term", "long_term", "project", "knowledge")

_NOISE_SET = {
    "ok",
    "oke",
    "ừ",
    "uh",
    "ờ",
    "hi",
    "hello",
    "xin chào",
    "chào",
    "cảm ơn",
    "thanks",
    "thank you",
    "test",
    "bye",
    "tạm biệt",
}

_SENSITIVE_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\bAIza[0-9A-Za-z\-_]{20,}\b"),
    re.compile(r"\bgsk_[0-9A-Za-z\-_]{20,}\b"),
    re.compile(r"\bnvapi-[0-9A-Za-z\-_]{20,}\b"),
    re.compile(r"\bsk-[0-9A-Za-z\-_]{20,}\b"),
    re.compile(r"(?i)\b(?:mật\s*khẩu|password|passcode|mã\s*pin|otp|cvv|secret\s*key)\s*[:=]\s*\S+"),
    re.compile(r"\b(?:\d[ -]*?){13,16}\b"),
)

_SLOT_RULES: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("user_name", re.compile(r"(?i)(?:tôi tên(?: là)?|mình tên(?: là)?|tên của tôi là|my name is)\s+([^.,;\n]+)")),
    ("profession", re.compile(r"(?i)(?:tôi là|mình là|nghề nghiệp(?: của tôi)? là|làm nghề|i am a|i work as)\s+([^.,;\n]+)")),
    ("location", re.compile(r"(?i)(?:tôi sống ở|mình ở|hiện đang ở|quê ở|i live in)\s+([^.,;\n]+)")),
    ("language", re.compile(r"(?i)(?:trả lời bằng|ngôn ngữ ưu tiên|luôn dùng tiếng)\s+([^.,;\n]+)")),
    ("style", re.compile(r"(?i)(?:phong cách trả lời|thích trả lời|hãy trả lời)\s+([^.,;\n]+)")),
    ("goal", re.compile(r"(?i)(?:mục tiêu(?: của tôi)? là|đang muốn|đang học|dự án hiện tại)\s+([^.,;\n]+)")),
)

_NEGATION_RE = re.compile(r"(?i)\b(?:không|chẳng|chưa|đừng|ngừng|bỏ|not|never|no longer|don't|do not)\b")

_TEST_CMD_RE = re.compile(
    r"(?i)^(?:test|kiểm\s*tra|chạy\s*thử|debug|ping|thử\s+nghiệm|demo)\b"
    r"|\b(?:câu\s+lệnh\s+test|unit\s*test|test\s+case)\b"
)
_RULE_DIRECTIVE_RE = re.compile(
    r"(?i)^(?:quy\s+tắc|system\s*instruction|nội\s*quy|luật|chỉ\s*dẫn\s*hệ\s*thống)\s*[:\-]"
    r"|^(?:từ\s+giờ|từ\s+nay|luôn\s+luôn|tuyệt\s+đối\s+(?:không|đừng)|hãy\s+(?:luôn|đừng|không))\b"
)
_ERROR_ARTIFACT_RE = re.compile(
    r"(?i)(?:^đã xảy ra lỗi|tất cả model đã thử|^http\s+(?:401|403|404|429|500|503)\b|mô hình chưa trả về)"
)
_JOKE_OR_TEMP_RE = re.compile(
    r"(?i)\b(?:nói\s+đùa|chọc\s+bạn|giỡn\s+chơi|just\s+kidding|jk\b|tạm\s+thời\s+hôm\s+nay|"
    r"hôm\s+nay\s+tôi\s+(?:hơi\s+)?(?:mệt|buồn\s+ngủ|chán|đói)|đồ\s+ngốc)\b"
)


@contextmanager
def _connect(db_path: Path | None = None) -> Iterator[sqlite3.Connection]:
    target = db_path or MEMORY_DB
    target.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(target), check_same_thread=False)
    try:
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS memories (
                id TEXT PRIMARY KEY,
                user_key TEXT NOT NULL,
                tier TEXT NOT NULL,
                slot TEXT NOT NULL DEFAULT '',
                title TEXT NOT NULL DEFAULT '',
                content TEXT NOT NULL,
                metadata_json TEXT NOT NULL DEFAULT '{}',
                importance REAL NOT NULL DEFAULT 0.7,
                is_private INTEGER NOT NULL DEFAULT 1,
                expires_at REAL,
                embedding_json TEXT NOT NULL,
                created_at REAL NOT NULL,
                updated_at REAL NOT NULL
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS projects (
                id TEXT PRIMARY KEY,
                user_key TEXT NOT NULL,
                name TEXT NOT NULL,
                goal TEXT NOT NULL DEFAULT '',
                status TEXT NOT NULL DEFAULT 'active',
                progress_pct INTEGER NOT NULL DEFAULT 0,
                notes TEXT NOT NULL DEFAULT '',
                embedding_json TEXT NOT NULL,
                created_at REAL NOT NULL,
                updated_at REAL NOT NULL
            )
            """
        )
        conn.execute("CREATE INDEX IF NOT EXISTS idx_mem_user_tier ON memories(user_key, tier)")
        conn.execute("CREATE INDEX IF NOT EXISTS idx_proj_user ON projects(user_key, status)")
        conn.commit()
        yield conn
    finally:
        conn.close()


def is_sensitive_content(text: str) -> bool:
    t = (text or "").strip()
    if not t:
        return False
    return any(p.search(t) for p in _SENSITIVE_PATTERNS)


def should_remember_text(text: str) -> Tuple[bool, str]:
    """Bộ lọc có chọn lọc: không lưu rác hội thoại, lệnh test, quy tắc tạm thời, lỗi hệ thống hoặc bí mật."""
    t = " ".join((text or "").strip().split())
    if not t or len(t) < 10:
        return False, "Nội dung quá ngắn, không cần ghi nhớ lâu dài."
    if t.lower().strip(".!?") in _NOISE_SET:
        return False, "Chỉ là câu xã giao thông thường."
    if is_sensitive_content(t):
        return False, "Phát hiện thông tin nhạy cảm (API key/mật khẩu/số thẻ); hệ thống từ chối tự động lưu."
    if _TEST_CMD_RE.search(t):
        return False, "Đây là câu lệnh kiểm thử/debug, không lưu vào trí nhớ dài hạn."
    if _RULE_DIRECTIVE_RE.search(t):
        return False, "Quy tắc/chỉ dẫn nên đặt ở mục Vai trò & Chỉ dẫn riêng thay vì trộn vào trí nhớ dài hạn."
    if _ERROR_ARTIFACT_RE.search(t):
        return False, "Không lưu thông báo lỗi hoặc kết quả hỏng vào trí nhớ dài hạn."
    if _JOKE_OR_TEMP_RE.search(t):
        return False, "Không tự ghi nhớ câu nói đùa hoặc trạng thái tạm thời."
    if t.endswith("?") and len(t) < 120:
        return False, "Không tự lưu câu hỏi thông thường vào trí nhớ dài hạn."
    return True, ""


def extract_slot(text: str, explicit_slot: str = "") -> str:
    if explicit_slot and explicit_slot.strip():
        return explicit_slot.strip().lower()[:48]
    for slot_name, pat in _SLOT_RULES:
        if pat.search(text or ""):
            return slot_name
    return ""


def _prune_expired_unlocked(conn: sqlite3.Connection) -> None:
    now = time.time()
    conn.execute("DELETE FROM memories WHERE expires_at IS NOT NULL AND expires_at <= ?", (now,))


def sync_legacy_long_term_memory(user_key: str = "default", db_path: Path | None = None) -> None:
    """Nhập dữ liệu từ memory.txt / long_term_memory.json cũ vào tầng long_term nếu DB chưa có."""
    u_key = storage._sanitize_user_key(user_key)
    legacy = storage.load_memory(user_key=u_key)
    if not legacy:
        return
    with _DB_LOCK:
        with _connect(db_path) as conn:
            cnt = conn.execute(
                "SELECT COUNT(*) FROM memories WHERE user_key = ? AND tier = 'long_term'",
                (u_key,),
            ).fetchone()[0]
            if cnt > 0:
                return
    for raw_line in legacy.splitlines():
        line = raw_line.strip().lstrip("-• ").strip()
        if line and not is_sensitive_content(line):
            upsert_memory(
                content=line,
                tier="long_term",
                user_key=u_key,
                resolve_conflicts="keep_both",
                db_path=db_path,
            )


def _has_polarity_conflict(text_a: str, text_b: str) -> bool:
    return bool(_NEGATION_RE.search(text_a)) != bool(_NEGATION_RE.search(text_b))


def detect_contradictions(
    content: str,
    *,
    user_key: str = "default",
    tier: str = "long_term",
    slot: str = "",
    db_path: Path | None = None,
) -> List[Dict[str, Any]]:
    """Phát hiện mâu thuẫn giữa thông tin mới và trí nhớ đang lưu."""
    u_key = storage._sanitize_user_key(user_key)
    eff_slot = extract_slot(content, explicit_slot=slot)
    cand_vec = knowledge_engine.local_semantic_vector(content)
    norm_new = " ".join((content or "").strip().lower().split())

    with _DB_LOCK:
        with _connect(db_path) as conn:
            _prune_expired_unlocked(conn)
            rows = conn.execute(
                "SELECT id, tier, slot, title, content, updated_at FROM memories WHERE user_key = ? AND tier = ?",
                (u_key, tier),
            ).fetchall()
            rows_vecs = conn.execute(
                "SELECT id, embedding_json FROM memories WHERE user_key = ? AND tier = ?",
                (u_key, tier),
            ).fetchall()

    vec_map = {}
    for rv in rows_vecs:
        try:
            vec_map[rv["id"]] = json.loads(rv["embedding_json"])
        except Exception:
            vec_map[rv["id"]] = []

    conflicts: List[Dict[str, Any]] = []
    for r in rows:
        old_text = str(r["content"] or "")
        norm_old = " ".join(old_text.strip().lower().split())
        if norm_old == norm_new:
            continue
        r_slot = str(r["slot"] or "")
        sim = knowledge_engine.cosine_similarity(cand_vec, vec_map.get(r["id"], []))

        reason = ""
        if eff_slot and r_slot and eff_slot == r_slot:
            reason = f"Cùng thuộc thông tin '{eff_slot}' nhưng nội dung khác trước"
        elif sim >= 0.42 and _has_polarity_conflict(content, old_text):
            reason = "Cùng chủ đề nhưng mang ý khẳng định/phủ định trái ngược"

        if reason:
            conflicts.append(
                {
                    "id": r["id"],
                    "tier": r["tier"],
                    "slot": r_slot,
                    "title": r["title"],
                    "content": old_text,
                    "similarity": round(sim, 3),
                    "reason": reason,
                }
            )
    return conflicts


def upsert_memory(
    *,
    content: str,
    tier: str = "long_term",
    user_key: str = "default",
    title: str = "",
    slot: str = "",
    importance: float = 0.75,
    ttl_hours: Optional[float] = None,
    metadata: Optional[Dict[str, Any]] = None,
    resolve_conflicts: str = "ask",  # "ask" | "replace" | "keep_both"
    allow_short_bypass: bool = False,
    db_path: Path | None = None,
) -> Dict[str, Any]:
    """Thêm hoặc cập nhật trí nhớ theo tầng, có lọc bảo mật và kiểm tra mâu thuẫn."""
    eff_tier = tier if tier in MEMORY_TIERS else "long_term"
    clean_content = " ".join((content or "").strip().split())
    if is_sensitive_content(clean_content):
        return {
            "ok": False,
            "status": "rejected_sensitive",
            "error": "Không lưu nội dung chứa thông tin nhạy cảm (API key/mật khẩu/số thẻ).",
            "conflicts": [],
        }
    if not allow_short_bypass:
        ok_mem, reason = should_remember_text(clean_content)
        if not ok_mem:
            return {"ok": False, "status": "rejected_noise", "error": reason, "conflicts": []}
    elif not clean_content:
        return {"ok": False, "status": "empty", "error": "Nội dung trí nhớ trống.", "conflicts": []}

    u_key = storage._sanitize_user_key(user_key)
    eff_slot = extract_slot(clean_content, explicit_slot=slot)

    # Kiểm tra trùng lặp chính xác
    with _DB_LOCK:
        with _connect(db_path) as conn:
            _prune_expired_unlocked(conn)
            existing = conn.execute(
                "SELECT id, content FROM memories WHERE user_key = ? AND tier = ?",
                (u_key, eff_tier),
            ).fetchall()
            for row in existing:
                if " ".join(row["content"].strip().lower().split()) == clean_content.lower():
                    return {
                        "ok": True,
                        "status": "unchanged",
                        "record": {"id": row["id"], "tier": eff_tier, "content": row["content"]},
                        "conflicts": [],
                    }

    conflicts = detect_contradictions(
        clean_content, user_key=u_key, tier=eff_tier, slot=eff_slot, db_path=db_path
    )
    if conflicts and resolve_conflicts == "ask":
        return {
            "ok": False,
            "status": "conflict",
            "error": "Phát hiện thông tin mâu thuẫn với trí nhớ hiện có.",
            "conflicts": conflicts,
            "slot": eff_slot,
        }

    vec = knowledge_engine.local_semantic_vector(clean_content)
    now = time.time()
    if eff_tier == "short_term" and ttl_hours is None:
        ttl_hours = 24.0
    expires_at = (now + float(ttl_hours) * 3600.0) if (ttl_hours is not None and ttl_hours > 0) else None
    mem_id = hashlib.sha1(f"{u_key}:{eff_tier}:{clean_content}:{now}".encode("utf-8")).hexdigest()[:12]
    replaced_ids: List[str] = []

    with _DB_LOCK:
        with _connect(db_path) as conn:
            if conflicts and resolve_conflicts == "replace":
                for c in conflicts:
                    conn.execute("DELETE FROM memories WHERE id = ? AND user_key = ?", (c["id"], u_key))
                    replaced_ids.append(c["id"])
            conn.execute(
                """
                INSERT INTO memories (id, user_key, tier, slot, title, content, metadata_json, importance, is_private, expires_at, embedding_json, created_at, updated_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    mem_id,
                    u_key,
                    eff_tier,
                    eff_slot,
                    (title or "").strip()[:100],
                    clean_content,
                    json.dumps(metadata or {}, ensure_ascii=False),
                    max(0.1, min(1.0, float(importance))),
                    1,
                    expires_at,
                    json.dumps(vec),
                    now,
                    now,
                ),
            )
            conn.commit()

    return {
        "ok": True,
        "status": "updated" if replaced_ids else "created",
        "replaced_ids": replaced_ids,
        "conflicts": conflicts,
        "record": {
            "id": mem_id,
            "user_key": u_key,
            "tier": eff_tier,
            "slot": eff_slot,
            "title": (title or "").strip(),
            "content": clean_content,
            "importance": importance,
            "expires_at": expires_at,
        },
    }


def list_memories(
    *,
    user_key: str = "default",
    tier: Optional[str] = None,
    db_path: Path | None = None,
) -> List[Dict[str, Any]]:
    u_key = storage._sanitize_user_key(user_key)
    with _DB_LOCK:
        with _connect(db_path) as conn:
            _prune_expired_unlocked(conn)
            conn.commit()
            if tier and tier in MEMORY_TIERS:
                rows = conn.execute(
                    """
                    SELECT id, user_key, tier, slot, title, content, importance, expires_at, created_at, updated_at
                    FROM memories
                    WHERE user_key = ? AND tier = ?
                    ORDER BY updated_at DESC
                    """,
                    (u_key, tier),
                ).fetchall()
            else:
                rows = conn.execute(
                    """
                    SELECT id, user_key, tier, slot, title, content, importance, expires_at, created_at, updated_at
                    FROM memories
                    WHERE user_key = ?
                    ORDER BY updated_at DESC
                    """,
                    (u_key,),
                ).fetchall()
    return [dict(r) for r in rows]


def update_memory(
    mem_id: str,
    new_content: str,
    *,
    user_key: str = "default",
    new_title: Optional[str] = None,
    db_path: Path | None = None,
) -> bool:
    u_key = storage._sanitize_user_key(user_key)
    clean = " ".join((new_content or "").strip().split())
    if not clean or is_sensitive_content(clean):
        return False
    vec = knowledge_engine.local_semantic_vector(clean)
    slot = extract_slot(clean)
    now = time.time()
    with _DB_LOCK:
        with _connect(db_path) as conn:
            if new_title is not None:
                cur = conn.execute(
                    """
                    UPDATE memories
                    SET content = ?, title = ?, slot = ?, embedding_json = ?, updated_at = ?
                    WHERE id = ? AND user_key = ?
                    """,
                    (clean, new_title.strip()[:100], slot, json.dumps(vec), now, mem_id, u_key),
                )
            else:
                cur = conn.execute(
                    """
                    UPDATE memories
                    SET content = ?, slot = ?, embedding_json = ?, updated_at = ?
                    WHERE id = ? AND user_key = ?
                    """,
                    (clean, slot, json.dumps(vec), now, mem_id, u_key),
                )
            conn.commit()
            return cur.rowcount > 0


def delete_memory(mem_id: str, *, user_key: str = "default", db_path: Path | None = None) -> bool:
    u_key = storage._sanitize_user_key(user_key)
    with _DB_LOCK:
        with _connect(db_path) as conn:
            cur = conn.execute("DELETE FROM memories WHERE id = ? AND user_key = ?", (mem_id, u_key))
            conn.commit()
            return cur.rowcount > 0


# ----------------------------------------------------------------------
# Project Memory (Dự án, mục tiêu, tiến độ)
# ----------------------------------------------------------------------
def upsert_project(
    *,
    name: str,
    goal: str = "",
    status: str = "active",
    progress_pct: int = 0,
    notes: str = "",
    project_id: str = "",
    user_key: str = "default",
    db_path: Path | None = None,
) -> Dict[str, Any]:
    u_key = storage._sanitize_user_key(user_key)
    clean_name = (name or "").strip()
    if not clean_name:
        raise ValueError("Tên dự án không được để trống.")
    clean_status = status if status in ("active", "paused", "done") else "active"
    pct = max(0, min(100, int(progress_pct)))
    combined = f"{clean_name} {goal} {notes}".strip()
    vec = knowledge_engine.local_semantic_vector(combined)
    now = time.time()
    pid = (project_id or "").strip() or hashlib.sha1(f"{u_key}:proj:{clean_name.lower()}".encode("utf-8")).hexdigest()[:10]

    with _DB_LOCK:
        with _connect(db_path) as conn:
            existing = conn.execute(
                "SELECT id FROM projects WHERE id = ? AND user_key = ?",
                (pid, u_key),
            ).fetchone()
            if existing:
                conn.execute(
                    """
                    UPDATE projects
                    SET name = ?, goal = ?, status = ?, progress_pct = ?, notes = ?, embedding_json = ?, updated_at = ?
                    WHERE id = ? AND user_key = ?
                    """,
                    (clean_name, goal.strip(), clean_status, pct, notes.strip(), json.dumps(vec), now, pid, u_key),
                )
            else:
                conn.execute(
                    """
                    INSERT INTO projects (id, user_key, name, goal, status, progress_pct, notes, embedding_json, created_at, updated_at)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (pid, u_key, clean_name, goal.strip(), clean_status, pct, notes.strip(), json.dumps(vec), now, now),
                )
            conn.commit()
    return {
        "id": pid,
        "name": clean_name,
        "goal": goal.strip(),
        "status": clean_status,
        "progress_pct": pct,
        "notes": notes.strip(),
    }


def list_projects(user_key: str = "default", db_path: Path | None = None) -> List[Dict[str, Any]]:
    u_key = storage._sanitize_user_key(user_key)
    with _DB_LOCK:
        with _connect(db_path) as conn:
            rows = conn.execute(
                "SELECT id, name, goal, status, progress_pct, notes, updated_at FROM projects WHERE user_key = ? ORDER BY updated_at DESC",
                (u_key,),
            ).fetchall()
    return [dict(r) for r in rows]


def delete_project(project_id: str, user_key: str = "default", db_path: Path | None = None) -> bool:
    u_key = storage._sanitize_user_key(user_key)
    with _DB_LOCK:
        with _connect(db_path) as conn:
            cur = conn.execute("DELETE FROM projects WHERE id = ? AND user_key = ?", (project_id, u_key))
            conn.commit()
            return cur.rowcount > 0


# ----------------------------------------------------------------------
# Truy xuất ngữ nghĩa đa tầng & Tìm lịch sử hội thoại cũ
# ----------------------------------------------------------------------
def retrieve_memories(
    query: str,
    *,
    user_key: str = "default",
    tiers: Tuple[str, ...] = ("long_term", "short_term", "knowledge"),
    top_k: int = 6,
    db_path: Path | None = None,
) -> List[Dict[str, Any]]:
    u_key = storage._sanitize_user_key(user_key)
    q = (query or "").strip()
    q_vec = knowledge_engine.local_semantic_vector(q) if q else []
    q_tokens = set(knowledge_engine._tokenize(q))

    with _DB_LOCK:
        with _connect(db_path) as conn:
            _prune_expired_unlocked(conn)
            conn.commit()
            placeholders = ",".join("?" for _ in tiers)
            rows = conn.execute(
                f"""
                SELECT id, tier, slot, title, content, importance, embedding_json, updated_at
                FROM memories
                WHERE user_key = ? AND tier IN ({placeholders})
                """,
                (u_key, *tiers),
            ).fetchall()

    scored: List[Tuple[float, Dict[str, Any]]] = []
    for r in rows:
        txt = str(r["content"] or "")
        sem = 0.0
        if q_vec:
            try:
                sem = max(0.0, knowledge_engine.cosine_similarity(q_vec, json.loads(r["embedding_json"])))
            except Exception:
                sem = 0.0
        toks = set(knowledge_engine._tokenize(txt))
        overlap = (len(q_tokens & toks) / max(1, len(q_tokens))) if q_tokens else 0.0
        tier_boost = 0.25 if r["tier"] == "long_term" else (0.15 if r["tier"] == "short_term" else 0.1)
        score = sem * 2.2 + overlap * 1.4 + float(r["importance"]) * 0.4 + tier_boost
        scored.append(
            (
                score,
                {
                    "id": r["id"],
                    "tier": r["tier"],
                    "slot": r["slot"],
                    "title": r["title"],
                    "content": txt,
                    "score": round(score, 3),
                },
            )
        )
    scored.sort(key=lambda x: x[0], reverse=True)
    return [item for _, item in scored[:top_k]]


def build_memory_context(
    query: str,
    *,
    user_key: str = "default",
    legacy_memory_text: str = "",
    working_context: str = "",
    top_k: int = 6,
    db_path: Path | None = None,
) -> str:
    """Tổng hợp ngữ cảnh trí nhớ liên quan (Long-term + Short-term + Project + Working)."""
    blocks: List[str] = []
    if legacy_memory_text and legacy_memory_text.strip():
        blocks.append(f"[Ghi chú dài hạn]\n{legacy_memory_text.strip()}")

    recalled = retrieve_memories(query, user_key=user_key, top_k=top_k, db_path=db_path)
    if recalled:
        tier_lines = [f"- ({m['tier']}) {m['content']}" for m in recalled]
        blocks.append("[Trí nhớ truy xuất theo ngữ cảnh]\n" + "\n".join(tier_lines))

    projects = [p for p in list_projects(user_key=user_key, db_path=db_path) if p["status"] == "active"]
    if projects:
        proj_lines = [
            f"- {p['name']} ({p['progress_pct']}%): {p['goal'] or p['notes'] or 'Đang triển khai'}"
            for p in projects[:4]
        ]
        blocks.append("[Dự án đang theo dõi]\n" + "\n".join(proj_lines))

    if working_context and working_context.strip():
        blocks.append(f"[Working Memory phiên hiện tại]\n{working_context.strip()}")

    return "\n\n".join(blocks).strip()


def search_chat_history(
    query: str,
    *,
    user_key: str = "default",
    sessions_dir: Path | None = None,
    shared_db_path: Path | None = None,
    max_results: int = 10,
) -> List[Dict[str, Any]]:
    """Tìm lại nội dung hội thoại cũ theo ngữ nghĩa + từ khóa trên cả SQLite dùng chung và JSON."""
    q = (query or "").strip()
    if not q:
        return []

    q_vec = knowledge_engine.local_semantic_vector(q)
    q_tokens = set(knowledge_engine._tokenize(q))
    q_lower = q.lower()
    hits: List[Tuple[float, Dict[str, Any]]] = []
    seen_keys: set[tuple[str, int]] = set()

    def _score_and_add(
        sess_id: str,
        sess_title: str,
        updated_at: str,
        idx: int,
        role: str,
        content: str,
    ) -> None:
        key = (sess_id, idx)
        if key in seen_keys:
            return
        txt = (content or "").strip()
        if not txt:
            return
        m_tokens = set(knowledge_engine._tokenize(txt))
        overlap = len(q_tokens & m_tokens) / max(1, len(q_tokens)) if q_tokens else 0.0
        exact = 1.0 if q_lower in txt.lower() else 0.0
        sem = max(
            0.0,
            knowledge_engine.cosine_similarity(
                q_vec, knowledge_engine.local_semantic_vector(txt[:1800])
            ),
        )
        score = exact * 2.0 + overlap * 1.3 + sem * 1.8
        if score < 0.28:
            return
        pos = txt.lower().find(q_lower)
        if pos != -1:
            start = max(0, pos - 90)
            end = min(len(txt), pos + len(q) + 180)
            snippet = ("..." if start > 0 else "") + txt[start:end] + ("..." if end < len(txt) else "")
        else:
            snippet = txt[:260] + ("..." if len(txt) > 260 else "")
        seen_keys.add(key)
        hits.append(
            (
                score,
                {
                    "session_id": sess_id,
                    "session_title": sess_title,
                    "updated_at": updated_at,
                    "msg_index": idx,
                    "role": role,
                    "snippet": snippet,
                    "score": round(score, 3),
                },
            )
        )

    # 1) Tìm trong SQLite dùng chung nếu không chỉ định riêng thư mục JSON
    if sessions_dir is None or shared_db_path is not None:
        try:
            from modules import shared_store

            sessions = shared_store.list_sessions(
                user_key=user_key, db_path=shared_db_path, sessions_dir=sessions_dir
            )
            for s in sessions:
                for idx, msg in enumerate(s.get("messages") or []):
                    _score_and_add(
                        str(s["id"]),
                        str(s.get("title") or "Cuộc trò chuyện"),
                        str(s.get("updated_at") or ""),
                        idx,
                        str(msg.get("role") or "user"),
                        str(msg.get("content") or ""),
                    )
        except Exception:
            pass

    # 2) Quét thư mục JSON (tương thích ngược hoặc test riêng)
    s_dir = sessions_dir or config.SESSIONS_DIR
    if s_dir.is_dir() and storage._sanitize_user_key(user_key) == "default":
        for path in s_dir.glob("*.json"):
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
            except Exception:
                continue
            if not isinstance(data, dict) or not data.get("id"):
                continue
            sess_id = str(data["id"])
            sess_title = str(data.get("title") or "Cuộc trò chuyện")
            updated_at = str(data.get("updated_at") or "")
            for idx, msg in enumerate(data.get("messages") or []):
                if not isinstance(msg, dict):
                    continue
                _score_and_add(
                    sess_id,
                    sess_title,
                    updated_at,
                    idx,
                    str(msg.get("role") or "user"),
                    str(msg.get("content") or ""),
                )

    hits.sort(key=lambda x: x[0], reverse=True)
    return [h for _, h in hits[:max_results]]
