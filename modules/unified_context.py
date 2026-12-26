from __future__ import annotations

"""
modules/unified_context.py
Unified Context Builder cho VTUS AI:
- Trước mỗi lượt hỏi, tự động thu thập ngữ cảnh từ Shared SQLite Store:
  lịch sử hội thoại thống nhất (không phụ thuộc model trước đó),
  trí nhớ 5 tầng, dự án, kho kiến thức RAG, và hồ sơ cá nhân.
- Chuẩn hóa thành gói ngữ cảnh thống nhất (UnifiedContextPacket) và lọc bỏ API key / bí mật
  trước khi gửi tới bất kỳ nhà cung cấp nào (Gemini, Groq, NVIDIA, OpenRouter).
- Ghi nhận thông tin mới an toàn sau khi lượt trả lời hoàn tất.
"""

from dataclasses import asdict, dataclass, field
from pathlib import Path
import re
from typing import Any, Dict, List, Optional

from modules import adaptive_engine, config, knowledge_engine, memory_engine, personalization, shared_store
from modules.security import redact_secrets


@dataclass
class UnifiedContextPacket:
    user_key: str
    session_id: str
    query: str
    history_messages: List[Dict[str, Any]] = field(default_factory=list)
    memory_context: str = ""
    persona_instruction: str = ""
    doc_context: str = ""
    working_notes: str = ""
    prior_models_used: List[str] = field(default_factory=list)
    continuity_note: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def _sanitize_text(text: str) -> str:
    return redact_secrets(text or "", config.all_configured_secrets())


def _sanitize_history(messages: List[Dict[str, Any]], limit: int) -> tuple[List[Dict[str, Any]], List[str]]:
    """
    Chuẩn hóa lịch sử hội thoại từ SQLite thành các lượt user/assistant thống nhất.
    Loại bỏ mọi secret nếu lỡ có trong nội dung và ghi nhận các model từng tham gia phiên.
    """
    trimmed = messages[-limit:] if limit > 0 else list(messages)
    cleaned: List[Dict[str, Any]] = []
    models_seen: List[str] = []

    for m in trimmed:
        if not isinstance(m, dict):
            continue
        role = str(m.get("role") or "user")
        if role not in ("user", "assistant", "system"):
            role = "assistant" if role == "model" else "user"
        content = _sanitize_text(str(m.get("content") or "").strip())
        if not content:
            continue
        m_used = str(m.get("model_used") or "").strip()
        if role == "assistant" and m_used and m_used not in models_seen:
            models_seen.append(m_used)
        cleaned.append({"role": role, "content": content})

    return cleaned, models_seen


def _exclude_trailing_current_user(messages: List[Dict[str, Any]], current_query: str) -> List[Dict[str, Any]]:
    """Nếu tin nhắn user hiện tại vừa được lưu vào DB, tách nó khỏi history_slice để tránh lặp 2 lần."""
    if not messages:
        return []
    last = messages[-1]
    if last.get("role") == "user":
        last_txt = str(last.get("content") or "").strip()
        q_clean = (current_query or "").strip()
        if not q_clean or q_clean in last_txt or last_txt in q_clean:
            return messages[:-1]
    return messages


def assemble_unified_context(
    *,
    query: str,
    session_id: str,
    user_key: str = "default",
    fallback_history: Optional[List[Dict[str, Any]]] = None,
    legacy_memory_text: str = "",
    profile: Optional[Dict[str, str]] = None,
    doc_context: str = "",
    include_rag: bool = True,
    active_word_title: str = "",
    session_title: str = "",
    history_limit: int = config.MAX_HISTORY_TURNS,
    shared_db_path: Path | None = None,
    memory_db_path: Path | None = None,
    knowledge_db_path: Path | None = None,
) -> UnifiedContextPacket:
    """
    Lắp ráp gói ngữ cảnh thống nhất cho VTUS AI trước khi định tuyến tới bất kỳ model nào.
    """
    clean_q = _sanitize_text((query or "").strip())

    # 1) Lấy lịch sử hội thoại từ SQLite dùng chung (fallback sang RAM nếu phiên chưa ghi DB)
    db_msgs = shared_store.get_session_messages(
        session_id,
        user_key=user_key,
        limit=max(history_limit + 2, 18),
        db_path=shared_db_path,
    )
    raw_msgs = db_msgs if db_msgs else list(fallback_history or [])
    prior_msgs = _exclude_trailing_current_user(raw_msgs, clean_q)
    normalized_history, models_seen = _sanitize_history(prior_msgs, limit=history_limit)

    # 2) Working Memory + Danh sách tài liệu trong Knowledge Base
    working_bits: List[str] = []
    if session_title:
        working_bits.append(f"Phiên hiện tại: {session_title}")
    if active_word_title:
        working_bits.append(f"Tài liệu Word đang mở: {active_word_title}")
    kb_docs = knowledge_engine.list_documents(user_key=user_key, db_path=knowledge_db_path)
    if kb_docs:
        working_bits.append("Kho kiến thức: " + ", ".join(d["filename"] for d in kb_docs[:5]))
    if len(models_seen) >= 1:
        working_bits.append("Mạch hội thoại liên tục qua các mô hình: " + " → ".join(models_seen[-3:]))
    adaptive_note = adaptive_engine.build_adaptive_context_block(user_key=user_key, current_query=clean_q)
    if adaptive_note:
        working_bits.append(adaptive_note)
    working_notes = " | ".join(working_bits)

    # 3) Shared Multi-tier Memory (Long-term + Short-term + Project + Working)
    memory_ctx = memory_engine.build_memory_context(
        clean_q,
        user_key=user_key,
        legacy_memory_text=_sanitize_text(legacy_memory_text),
        working_context=working_notes,
        top_k=6,
        db_path=memory_db_path,
    )
    memory_ctx = _sanitize_text(memory_ctx)

    # 4) Persona & Hồ sơ người dùng (phân tách riêng theo user_key)
    eff_profile = profile or personalization.load_profile(user_key=user_key)
    persona_inst = _sanitize_text(personalization.build_persona_instruction(eff_profile))

    # 5) Knowledge RAG nếu chưa có doc_context truyền vào
    eff_doc_ctx = _sanitize_text(doc_context)
    if include_rag and not eff_doc_ctx and clean_q and kb_docs:
        rag_res = knowledge_engine.query_knowledge(
            clean_q,
            user_key=user_key,
            top_k=5,
            max_chars=7000,
            db_path=knowledge_db_path,
        )
        if rag_res.get("ok") and rag_res.get("context_text"):
            eff_doc_ctx = _sanitize_text(str(rag_res["context_text"]))

    continuity_note = ""
    if normalized_history:
        continuity_note = (
            "Danh tính thống nhất: Bạn là VTUS AI duy nhất. Toàn bộ các lượt trò chuyện trước trong lịch sử "
            "đều là câu trả lời của chính bạn (dù bên dưới hệ thống có thể đã điều phối giữa nhiều mô hình khác nhau). "
            "Hãy tiếp nối trực tiếp đúng mạch hội thoại, tuyệt đối không nói mình không biết các lượt trước."
        )

    return UnifiedContextPacket(
        user_key=user_key,
        session_id=session_id,
        query=clean_q,
        history_messages=normalized_history,
        memory_context=memory_ctx,
        persona_instruction=persona_inst,
        doc_context=eff_doc_ctx,
        working_notes=working_notes,
        prior_models_used=models_seen,
        continuity_note=continuity_note,
    )


_EXPLICIT_REMEMBER_RE = re.compile(
    r"(?i)^(?:hãy\s+)?(?:ghi\s+nhớ|nhớ\s+giúp(?:\s+tôi|\s+mình)?|lưu\s+(?:vào\s+)?trí\s+nhớ|remember\s+that)\s*[:\-]?\s*(.+)$"
)
_EXPLICIT_PREF_RE = re.compile(
    r"(?i)\b(?:tôi tên là|mình tên là|tôi đang làm dự án|mục tiêu của tôi là|sở thích của tôi là|tôi thích dùng|mình thích dùng)\b"
)
_PREF_IDENTITY_RE = re.compile(r"(?i)\b(?:tôi|mình)\s+là\s+(?!ai\b|gì\b|đồ\b|test\b)([A-Za-zÀ-ỹ0-9][^?!]{2,60})")


def capture_turn_memory(
    user_query: str,
    *,
    user_key: str = "default",
    session_id: str = "",
    db_path: Path | None = None,
) -> Optional[Dict[str, Any]]:
    """
    Chỉ ghi nhớ có chọn lọc khi người dùng yêu cầu nhớ hoặc nêu thông tin hồ sơ/sở thích rõ ràng.
    Từ chối câu hỏi, câu lệnh test, quy tắc tạm thời và bí mật nhạy cảm.
    """
    q = " ".join((user_query or "").strip().split())
    if not q or len(q) > 400 or q.endswith("?"):
        return None

    # Ghi nhận tín hiệu phong cách/mức độ chi tiết nếu người dùng nêu rõ (không sửa system prompt/bảo mật)
    try:
        adaptive_engine.capture_preference_signal(q, user_key=user_key)
    except Exception:
        pass

    m = _EXPLICIT_REMEMBER_RE.match(q)
    candidate = m.group(1).strip() if m else (q if (_EXPLICIT_PREF_RE.search(q) or _PREF_IDENTITY_RE.search(q)) else "")
    if not candidate:
        return None

    ok_mem, _ = memory_engine.should_remember_text(candidate)
    if not ok_mem:
        return None

    res = memory_engine.upsert_memory(
        content=candidate,
        tier="long_term",
        user_key=user_key,
        importance=0.85 if m else 0.75,
        resolve_conflicts="replace",
        db_path=db_path,
    )
    if res.get("ok") and res.get("status") in ("created", "updated"):
        shared_store.log_event(
            level="INFO",
            category="memory_capture",
            message=f"Đã cập nhật trí nhớ dài hạn ({res['status']})",
            user_key=user_key,
            session_id=session_id,
        )
    return res
