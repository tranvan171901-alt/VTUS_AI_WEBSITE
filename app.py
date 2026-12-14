from __future__ import annotations

import json
from pathlib import Path
import time
from typing import Any, Dict, List
import uuid

import streamlit as st

from modules import brain

try:
    from modules import web_search
except Exception:
    web_search = None  # type: ignore[assignment]

try:
    from modules import storage
except Exception:
    storage = None  # type: ignore[assignment]

st.set_page_config(
    page_title="VTUS AI",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded",
)

DATA_DIR = Path(__file__).resolve().parent / "data"
SESSIONS_DIR = DATA_DIR / "sessions"
MEMORY_FILE = DATA_DIR / "long_term_memory.txt"
DATA_DIR.mkdir(parents=True, exist_ok=True)
SESSIONS_DIR.mkdir(parents=True, exist_ok=True)

DEFAULT_MEMORY = "VTUS AI là trợ lý AI cá nhân do Trần Văn Tú phát triển."


def _load_memory() -> str:
    if storage is not None:
        for fn_name in ("load_memory", "get_memory", "read_memory"):
            fn = getattr(storage, fn_name, None)
            if callable(fn):
                try:
                    val = fn()
                    if isinstance(val, str) and val.strip():
                        return val.strip()
                except Exception:
                    pass
    if MEMORY_FILE.exists():
        try:
            txt = MEMORY_FILE.read_text(encoding="utf-8").strip()
            if txt:
                return txt
        except Exception:
            pass
    return DEFAULT_MEMORY


def _save_memory(text: str) -> None:
    cleaned = (text or "").strip()
    if storage is not None:
        for fn_name in ("save_memory", "set_memory", "write_memory"):
            fn = getattr(storage, fn_name, None)
            if callable(fn):
                try:
                    fn(cleaned)
                except Exception:
                    pass
    try:
        MEMORY_FILE.write_text(cleaned, encoding="utf-8")
    except Exception:
        pass


def _session_path(sid: str) -> Path:
    safe_id = "".join(ch for ch in sid if ch.isalnum() or ch in ("-", "_")) or "default"
    return SESSIONS_DIR / f"{safe_id}.json"


def _load_all_sessions() -> Dict[str, Dict[str, Any]]:
    loaded: Dict[str, Dict[str, Any]] = {}
    for p in sorted(SESSIONS_DIR.glob("*.json"), key=lambda x: x.stat().st_mtime, reverse=True):
        try:
            data = json.loads(p.read_text(encoding="utf-8"))
            if isinstance(data, dict) and data.get("id"):
                loaded[str(data["id"])] = {
                    "id": str(data["id"]),
                    "title": str(data.get("title") or "Cuộc trò chuyện mới"),
                    "messages": list(data.get("messages") or []),
                    "updated_at": float(data.get("updated_at") or p.stat().st_mtime),
                }
        except Exception:
            continue
    return loaded


def _save_session(session: Dict[str, Any]) -> None:
    sid = str(session.get("id") or "")
    if not sid:
        return
    payload = {
        "id": sid,
        "title": str(session.get("title") or "Cuộc trò chuyện mới"),
        "messages": list(session.get("messages") or []),
        "updated_at": time.time(),
    }
    try:
        _session_path(sid).write_text(
            json.dumps(payload, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
    except Exception:
        pass


def _delete_session_file(sid: str) -> None:
    try:
        p = _session_path(sid)
        if p.exists():
            p.unlink()
    except Exception:
        pass


def _create_session(title: str = "Cuộc trò chuyện mới") -> str:
    sid = uuid.uuid4().hex[:10]
    sessions_map: Dict[str, Dict[str, Any]] = st.session_state["vtus_sessions"]
    sessions_map[sid] = {
        "id": sid,
        "title": title,
        "messages": [],
        "updated_at": time.time(),
    }
    st.session_state["vtus_current_sid"] = sid
    _save_session(sessions_map[sid])
    return sid


def _run_web_search(query: str) -> tuple[str, List[Dict[str, str]], str]:
    """Trả về (context_text, danh_sách_nguồn, ghi_chú_trạng_thái)."""
    if web_search is None:
        return "", [], ""
    fn = getattr(web_search, "search_web", None) or getattr(web_search, "search", None)
    if not callable(fn):
        return "", [], ""
    try:
        result = fn(query, max_results=4)
    except TypeError:
        try:
            result = fn(query)
        except Exception:
            return "", [], ""
    except Exception:
        return "", [], ""

    if isinstance(result, dict):
        if result.get("ok"):
            ctx = str(result.get("context_text") or "").strip()
            sources = [s for s in (result.get("results") or []) if isinstance(s, dict)]
            if ctx:
                return ctx, sources, "🌐 Đã lấy dữ liệu từ Internet"
        return "", [], ""

    if isinstance(result, str) and result.strip():
        return result.strip(), [], "🌐 Đã lấy dữ liệu từ Internet"
    return "", [], ""


def _init_state() -> None:
    if not isinstance(st.session_state.get("vtus_sessions"), dict):
        st.session_state["vtus_sessions"] = _load_all_sessions()
    if not st.session_state["vtus_sessions"]:
        _create_session()
    cur_sid = st.session_state.get("vtus_current_sid")
    if not cur_sid or cur_sid not in st.session_state["vtus_sessions"]:
        st.session_state["vtus_current_sid"] = next(iter(st.session_state["vtus_sessions"].keys()))
    if "vtus_memory" not in st.session_state:
        st.session_state["vtus_memory"] = _load_memory()
    if "vtus_uploader_key" not in st.session_state:
        st.session_state["vtus_uploader_key"] = 0


_init_state()
sessions_dict: Dict[str, Dict[str, Any]] = st.session_state["vtus_sessions"]

# ----------------------------------------------------------------------
# Thanh bên (Sidebar)
# ----------------------------------------------------------------------
with st.sidebar:
    st.markdown("## ⚡ VTUS AI")

    model_labels = list(brain.MODEL_OPTIONS.keys())
    selected_label = st.selectbox("Chọn mô hình AI", options=model_labels, index=0)
    selected_model = brain.MODEL_OPTIONS[selected_label]

    with st.expander("🧠 Trí nhớ dài hạn", expanded=False):
        mem_input = st.text_area(
            "Nội dung ghi nhớ",
            value=st.session_state["vtus_memory"],
            height=110,
            label_visibility="collapsed",
        )
        if st.button("Lưu trí nhớ", use_container_width=True):
            st.session_state["vtus_memory"] = mem_input.strip()
            _save_memory(st.session_state["vtus_memory"])
            st.success("Đã lưu trí nhớ.")

    with st.expander("⚙️ Cài đặt nâng cao", expanded=False):
        temperature = st.slider("Độ sáng tạo", min_value=0.0, max_value=1.2, value=0.7, step=0.05)

    if st.button("➕ Cuộc trò chuyện mới", use_container_width=True):
        _create_session()
        st.rerun()

    st.caption("Phiên trò chuyện")
    ordered_ids = sorted(
        sessions_dict.keys(),
        key=lambda k: sessions_dict[k].get("updated_at", 0.0),
        reverse=True,
    )
    for sid in ordered_ids:
        sess = sessions_dict[sid]
        is_active = sid == st.session_state["vtus_current_sid"]
        msg_count = len(sess.get("messages") or [])
        short_title = (sess.get("title") or "Cuộc trò chuyện mới").strip()
        if len(short_title) > 28:
            short_title = short_title[:28].rstrip() + "..."
        prefix = "▸ " if is_active else ""

        col_btn, col_del = st.columns([0.82, 0.18])
        with col_btn:
            if st.button(
                f"{prefix}{short_title} ({msg_count})",
                key=f"sel_{sid}",
                use_container_width=True,
            ):
                st.session_state["vtus_current_sid"] = sid
                st.rerun()
        with col_del:
            if st.button("🗑️", key=f"del_{sid}", use_container_width=True):
                _delete_session_file(sid)
                del sessions_dict[sid]
                if not sessions_dict:
                    _create_session()
                elif st.session_state["vtus_current_sid"] == sid:
                    st.session_state["vtus_current_sid"] = next(iter(sessions_dict.keys()))
                st.rerun()

# ----------------------------------------------------------------------
# Khu vực trò chuyện chính
# ----------------------------------------------------------------------
current_session = sessions_dict[st.session_state["vtus_current_sid"]]
st.title(current_session.get("title") or "VTUS AI")

for msg in current_session["messages"]:
    role = msg.get("role", "assistant")
    with st.chat_message(role):
        st.markdown(msg.get("content", ""))
        if msg.get("meta"):
            st.caption(msg["meta"])

uploaded_files = st.file_uploader(
    "Đính kèm tài liệu hoặc ảnh",
    type=["pdf", "docx", "doc", "xlsx", "xls", "csv", "txt", "png", "jpg", "jpeg", "webp"],
    accept_multiple_files=True,
    key=f"uploader_{st.session_state['vtus_uploader_key']}",
    label_visibility="collapsed",
)

user_input = st.chat_input(
    "Nhập câu hỏi hoặc đính kèm tài liệu (PDF, Word, Excel, CSV, TXT) cho VTUS AI..."
)

if user_input and user_input.strip():
    raw_prompt = user_input.strip()
    if not current_session["messages"]:
        current_session["title"] = raw_prompt[:48]

    enriched_prompt, doc_note, media_parts = brain.build_enriched_prompt(
        raw_prompt, uploaded_files or None
    )

    user_msg_entry: Dict[str, Any] = {"role": "user", "content": raw_prompt}
    if doc_note:
        user_msg_entry["meta"] = f"📎 {doc_note}"
    current_session["messages"].append(user_msg_entry)
    _save_session(current_session)

    with st.chat_message("user"):
        st.markdown(raw_prompt)
        if doc_note:
            st.caption(f"📎 {doc_note}")

    with st.chat_message("assistant"):
        search_ctx = ""
        search_sources: List[Dict[str, str]] = []
        status_badges: List[str] = []

        if brain.needs_web(raw_prompt):
            with st.spinner("Đang tìm thông tin mới nhất trên Internet..."):
                search_ctx, search_sources, search_badge = _run_web_search(raw_prompt)
                if search_badge:
                    status_badges.append(search_badge)

        if status_badges:
            st.caption(" · ".join(status_badges))

        sys_prompt = brain.build_system_instruction(
            long_term_memory=st.session_state["vtus_memory"],
            search_context=search_ctx,
        )

        history_before = current_session["messages"][:-1]
        placeholder = st.empty()
        full_reply = ""
        t0 = time.perf_counter()
        first_token_t: float | None = None

        try:
            for chunk in brain.stream_reply(
                prompt=enriched_prompt,
                history=history_before,
                model_name=selected_model,
                system_instruction=sys_prompt,
                temperature=temperature,
                media_parts=media_parts or None,
                use_grounding=brain.needs_web(raw_prompt),
            ):
                if first_token_t is None:
                    first_token_t = time.perf_counter()
                full_reply += chunk
                placeholder.markdown(full_reply + "▌")

            if search_sources and "**Nguồn tham khảo:**" not in full_reply:
                links_md = []
                for src in search_sources[:4]:
                    title = (src.get("title") or "").strip()
                    url = (src.get("url") or "").strip()
                    if title and url:
                        links_md.append(f"- [{title}]({url})")
                if links_md:
                    full_reply += "\n\n---\n**Nguồn tham khảo:**\n" + "\n".join(links_md)

            placeholder.markdown(full_reply)
            total_t = time.perf_counter() - t0
            ttft = (first_token_t - t0) if first_token_t is not None else total_t
            meta_parts = [f"⏱️ Bắt đầu trả lời sau {ttft:.1f}s · hoàn tất sau {total_t:.1f}s"]
            if status_badges:
                meta_parts.insert(0, " · ".join(status_badges))
            meta_text = " · ".join(meta_parts)
            st.caption(meta_text)

            current_session["messages"].append(
                {"role": "assistant", "content": full_reply, "meta": meta_text}
            )
            current_session["updated_at"] = time.time()
            _save_session(current_session)

        except Exception as exc:
            err_msg = f"⚠️ Không thể tạo phản hồi: {exc}"
            placeholder.error(err_msg)

    if uploaded_files:
        st.session_state["vtus_uploader_key"] += 1
        st.rerun()
