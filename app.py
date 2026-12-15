from __future__ import annotations

from datetime import datetime
import html
import json
from pathlib import Path
import queue
import random
import re
import threading
import time
from typing import Any
import uuid

import streamlit as st

from modules import brain, storage
from modules.word_exporter import (
    docx_bytes_to_preview_html,
    extract_doc_title,
    is_word_edit_request,
    make_docx_filename,
    markdown_to_docx_bytes,
    wants_word_file,
)

# --- Gắn ngữ cảnh Streamlit cho luồng nền (tùy phiên bản; thiếu thì bỏ qua) ---
try:
    from streamlit.runtime.scriptrunner import add_script_run_ctx, get_script_run_ctx
except Exception:  # noqa: BLE001
    add_script_run_ctx = None  # type: ignore[assignment]
    get_script_run_ctx = None  # type: ignore[assignment]

# --- Module tìm kiếm web (tùy chọn) ------------------------------------------
web_search = None  # luôn được gán, tránh lỗi "possibly unbound"
try:
    from modules import web_search  # type: ignore[no-redef]
except Exception:
    try:
        import web_search  # type: ignore[no-redef]
    except Exception:
        web_search = None
HAS_WEB_SEARCH = web_search is not None

st.set_page_config(page_title="VTUS AI", page_icon="⚡", layout="wide")

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
SESSIONS_DIR = DATA_DIR / "sessions"
SESSIONS_DIR.mkdir(parents=True, exist_ok=True)

ALLOWED_UPLOAD_TYPES = ["pdf", "docx", "doc", "csv", "xlsx", "xls", "txt", "png", "jpg", "jpeg", "webp"]
HISTORY_LIMIT = 6          # số tin nhắn lịch sử gửi kèm mỗi lượt
TIMER_TICK = 0.1           # giây: tần suất cập nhật đồng hồ khi AI đang suy nghĩ
RENDER_INTERVAL = 0.05     # giây: tần suất vẽ lại chữ khi đang stream

_EXTRA_WEB_RE = re.compile(
    r"hôm nay|hiện nay|hiện tại|mới nhất|gần đây|tin tức|tỷ giá|tỉ giá|giá bao nhiêu"
    r"|giá vàng|giá xăng|thời tiết|năm nay|tuần này|tháng này|cập nhật|thông tư|nghị định"
    r"|\b20\d{2}\b|latest|today|news|price|current|https?://",
    re.IGNORECASE,
)

ALL_SUGGESTIONS = [
    "Lên kế hoạch học và ôn tập hiệu quả trong 1 tuần",
    "Giải thích nhanh khái niệm này bằng ví dụ thực tế, dễ hiểu",
    "Tóm tắt ý chính giúp mình cho gọn và dễ nhớ",
    "Gợi ý thực đơn ăn uống nhanh gọn, tiết kiệm hôm nay",
    "Sắp xếp lại lịch trình ngày sao cho đỡ rối và bớt trễ việc",
    "Kiểm tra và sửa lỗi giúp mình đoạn code hoặc văn bản này",
    "So sánh ưu nhược điểm của 2 lựa chọn để mình dễ quyết định",
    "Gợi ý cách quản lý chi tiêu cá nhân hằng tháng đơn giản",
    "Soạn giúp mình tin nhắn hoặc email ngắn gọn, lịch sự",
    "Tạo bộ câu hỏi ôn tập trắc nghiệm để tự kiểm tra kiến thức",
    "Gợi ý cách khắc phục thói quen trì hoãn khi làm việc",
    "Cập nhật thông tin mới nhất về chủ đề mình đang quan tâm",
]

st.markdown(
    """
    <style>
    @media (max-width: 640px) {
        .vtus-quick-wrap .stButton > button {
            font-size: 0.72rem !important;
            line-height: 1.15 !important;
            padding: 0.25rem 0.42rem !important;
            min-height: 1.7rem !important;
            white-space: normal !important;
            text-align: left !important;
        }
        .vtus-quick-wrap [data-testid="column"] {
            padding-left: 0.16rem !important;
            padding-right: 0.16rem !important;
        }
    }
    .vtus-a4-scroll {
        max-height: 640px;
        overflow: auto;
        background: #1e293b;
        padding: 14px 10px;
        border-radius: 10px;
    }
    .vtus-a4-sheet {
        margin: 0 auto;
        background: #ffffff;
        color: #111827;
        font-family: "Times New Roman", Times, serif;
        line-height: 1.35;
        box-shadow: 0 4px 18px rgba(0, 0, 0, 0.28);
        border-radius: 2px;
        box-sizing: border-box;
    }
    .vtus-a4-sheet h1 { font-size: 1.35em; text-align: center; margin: 0 0 10px 0; color: #0f172a; }
    .vtus-a4-sheet h2 { font-size: 1.18em; margin: 12px 0 6px 0; color: #1e3a8a; }
    .vtus-a4-sheet h3 { font-size: 1.08em; margin: 10px 0 4px 0; color: #1e293b; }
    .vtus-a4-sheet p { margin: 0 0 8px 0; }
    .vtus-a4-sheet table { width: 100%; border-collapse: collapse; margin: 8px 0 12px 0; font-size: 0.92em; }
    .vtus-a4-sheet th, .vtus-a4-sheet td { border: 1px solid #94a3b8; padding: 5px 7px; text-align: left; }
    .vtus-a4-sheet th { background: #e2e8f0; font-weight: bold; }
    </style>
    """,
    unsafe_allow_html=True,
)


# ----------------------------------------------------------------------
# Tương thích nhiều phiên bản Streamlit (use_container_width đã bị loại bỏ)
# ----------------------------------------------------------------------
def _st_version() -> tuple:
    parts = []
    for piece in str(getattr(st, "__version__", "0")).split(".")[:3]:
        digits = "".join(ch for ch in piece if ch.isdigit())
        parts.append(int(digits) if digits else 0)
    return tuple(parts)


_NEW_WIDTH_API = _st_version() >= (1, 50, 0)


def _wide(fn, *args, **kwargs):
    options = (
        ({"width": "stretch"}, {"use_container_width": True})
        if _NEW_WIDTH_API
        else ({"use_container_width": True}, {"width": "stretch"})
    )
    for extra in options:
        try:
            return fn(*args, **kwargs, **extra)
        except (TypeError, st.errors.StreamlitAPIException):
            continue
    return fn(*args, **kwargs)


def _clean_model_label(label: str) -> str:
    cleaned = label.replace("|", " ").replace("·", " ")
    return " ".join(cleaned.split())


def _get_clean_model_options() -> dict[str, str]:
    raw_options = getattr(
        brain,
        "MODEL_OPTIONS",
        {"Gemini 2.5 Flash": "gemini:gemini-2.5-flash"},
    )
    return {_clean_model_label(k): v for k, v in raw_options.items()}


# ----------------------------------------------------------------------
# Phiên trò chuyện & Tài liệu xem trước A4
# ----------------------------------------------------------------------
def _pick_suggestions(count: int = 4, exclude: list[str] | None = None) -> list[str]:
    excluded_set = set(exclude or [])
    pool = [item for item in ALL_SUGGESTIONS if item not in excluded_set]
    if len(pool) < count:
        pool = list(ALL_SUGGESTIONS)
    return random.sample(pool, k=min(count, len(pool)))


def _session_file(session_id: str) -> Path:
    safe_id = "".join(ch for ch in (session_id or "") if ch.isalnum() or ch in ("-", "_"))
    if not safe_id:
        safe_id = "default"
    target = (SESSIONS_DIR / f"{safe_id}.json").resolve()
    if target.parent != SESSIONS_DIR.resolve():
        return (SESSIONS_DIR / "default.json").resolve()
    return target


def _create_new_session_record(title: str = "Cuộc trò chuyện mới") -> dict:
    now = datetime.now().isoformat(timespec="seconds")
    record = {
        "id": str(uuid.uuid4())[:8],
        "title": title,
        "updated_at": now,
        "messages": [],
    }
    _save_session_record(record)
    return record


def _load_all_sessions() -> list[dict]:
    sessions: list[dict] = []
    for path in SESSIONS_DIR.glob("*.json"):
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(data, dict) and data.get("id"):
                sessions.append({
                    "id": str(data["id"]),
                    "title": str(data.get("title") or "Cuộc trò chuyện mới"),
                    "updated_at": str(data.get("updated_at") or ""),
                    "messages": data.get("messages") if isinstance(data.get("messages"), list) else [],
                })
        except Exception:
            continue

    sessions.sort(key=lambda s: s["updated_at"], reverse=True)
    if not sessions:
        sessions.append(_create_new_session_record())
    return sessions


def _ensure_startup_empty_session(sessions: list[dict]) -> tuple[list[dict], str]:
    for s in sessions:
        if not s.get("messages"):
            return sessions, s["id"]
    new_sess = _create_new_session_record()
    sessions.insert(0, new_sess)
    return sessions, new_sess["id"]


def _save_session_record(record: dict) -> None:
    path = _session_file(record["id"])
    tmp_path = path.with_suffix(".json.tmp")
    payload = json.dumps(record, ensure_ascii=False, indent=2)
    tmp_path.write_text(payload, encoding="utf-8")
    tmp_path.replace(path)


def _delete_session_record(session_id: str) -> None:
    path = _session_file(session_id)
    try:
        if path.parent.resolve() == SESSIONS_DIR.resolve() and path.exists():
            path.unlink()
    except OSError:
        pass


def _make_session_title(first_user_msg: str) -> str:
    cleaned = " ".join((first_user_msg or "").strip().split())
    if not cleaned:
        return "Cuộc trò chuyện mới"
    return cleaned[:34] + ("..." if len(cleaned) > 34 else "")


def _history_before_last_user(messages: list[dict]) -> list[dict]:
    for i in range(len(messages) - 1, -1, -1):
        if messages[i].get("role") == "user":
            return messages[:i][-HISTORY_LIMIT:]
    return []


def _is_error_message(text: str) -> bool:
    t = (text or "").strip()
    lower = t.lower()
    return (
        t.startswith("Đã xảy ra lỗi")
        or t.startswith("Chưa cấu hình")
        or t.startswith("Tất cả model đã thử")
        or t.startswith("Mô hình chưa trả về")
        or t.startswith("Không gọi được Ollama")
        or t.startswith("HTTP 404")
        or t.startswith("HTTP 429")
        or t.startswith("HTTP 503")
        or lower.startswith("xin lỗi, tôi không thể thực hiện yêu cầu")
        or lower.startswith("xin lỗi, tôi không thể cung cấp dự đoán")
        or lower.startswith("xin lỗi, tôi không thể giúp bạn")
    )


def _set_active_document(markdown_text: str, custom_title: str | None = None) -> None:
    clean_md = (markdown_text or "").strip()
    if not clean_md:
        return
    title = (custom_title or "").strip() or extract_doc_title(clean_md)
    docx_bytes = markdown_to_docx_bytes(clean_md, doc_title=title)
    st.session_state.active_doc_md = clean_md
    st.session_state.active_doc_title = title
    st.session_state.active_doc_docx = docx_bytes
    st.session_state.preview_page = 1
    st.session_state.show_right_preview = True


def _split_pages_html(raw_html: str) -> list[str]:
    content = (raw_html or "").strip()
    if not content:
        return ["<p>Chưa có nội dung tài liệu.</p>"]
    blocks = [
        b.strip()
        for b in re.split(r"(?=<(?:h[1-3]|p|ul|ol|table|blockquote|hr)\b)", content, flags=re.IGNORECASE)
        if b.strip()
    ]
    if not blocks:
        return [content]
    pages: list[str] = []
    chunk: list[str] = []
    char_count = 0
    for blk in blocks:
        approx_len = len(re.sub(r"<[^>]+>", "", blk))
        if chunk and (char_count + approx_len > 2200 or len(chunk) >= 8):
            pages.append("\n".join(chunk))
            chunk = [blk]
            char_count = approx_len
        else:
            chunk.append(blk)
            char_count += approx_len
    if chunk:
        pages.append("\n".join(chunk))
    return pages


def _render_right_a4_panel() -> None:
    st.markdown("### 📄 Xem trước tài liệu (A4)")

    docx_bytes: bytes = st.session_state.get("active_doc_docx") or b""
    doc_md: str = st.session_state.get("active_doc_md") or ""
    doc_title: str = st.session_state.get("active_doc_title") or "Tai_lieu_VTUS_AI"

    if not docx_bytes and doc_md:
        docx_bytes = markdown_to_docx_bytes(doc_md, doc_title=doc_title)
        st.session_state.active_doc_docx = docx_bytes

    if not docx_bytes:
        st.info(
            "Chưa có tài liệu nào được tạo. Hãy yêu cầu AI viết hoặc xuất tài liệu Word "
            "(ví dụ: *Tạo báo cáo Word về...*)."
        )
        return

    st.markdown(f"**Tiêu đề:** {html.escape(doc_title)}")

    c_zoom1, c_zoom2, c_zoom3, c_dl = st.columns([0.8, 0.8, 1.0, 1.8])
    with c_zoom1:
        if _wide(st.button, "➖", help="Thu nhỏ", key="btn_zoom_out"):
            st.session_state.preview_zoom = max(70, int(st.session_state.preview_zoom) - 10)
            st.rerun()
    with c_zoom2:
        if _wide(st.button, "➕", help="Phóng to", key="btn_zoom_in"):
            st.session_state.preview_zoom = min(140, int(st.session_state.preview_zoom) + 10)
            st.rerun()
    with c_zoom3:
        st.markdown(
            f"<div style='text-align:center;padding-top:6px;font-weight:600;'>{st.session_state.preview_zoom}%</div>",
            unsafe_allow_html=True,
        )
    with c_dl:
        _wide(
            st.download_button,
            label="⬇️ Tải .DOCX",
            data=docx_bytes,
            file_name=make_docx_filename(doc_title),
            mime="application/vnd.openxmlformats-officedocument.wordprocessingml.document",
            key="right_download_docx",
        )

    preview_info = docx_bytes_to_preview_html(docx_bytes)
    pages = _split_pages_html(str(preview_info.get("html") or ""))
    total_pages = max(1, len(pages))
    current_page = max(1, min(int(st.session_state.preview_page), total_pages))
    st.session_state.preview_page = current_page

    p_prev, p_info, p_next = st.columns([1.2, 1.4, 1.2])
    with p_prev:
        if _wide(st.button, "◀ Trước", disabled=(current_page <= 1), key="btn_prev_page"):
            st.session_state.preview_page = current_page - 1
            st.rerun()
    with p_info:
        st.markdown(
            f"<div style='text-align:center;padding-top:6px;'>Trang {current_page}/{total_pages}</div>",
            unsafe_allow_html=True,
        )
    with p_next:
        if _wide(st.button, "Sau ▶", disabled=(current_page >= total_pages), key="btn_next_page"):
            st.session_state.preview_page = current_page + 1
            st.rerun()

    scale = int(st.session_state.preview_zoom) / 100.0
    a4_width_px = int(595 * scale)
    a4_min_height_px = int(842 * scale)
    font_pt = round(11.5 * scale, 2)
    pad_top = round(25 * scale, 1)
    pad_right = round(20 * scale, 1)
    pad_bottom = round(25 * scale, 1)
    pad_left = round(30 * scale, 1)

    page_html = pages[current_page - 1]
    st.markdown(
        f"""
        <div class="vtus-a4-scroll">
            <div class="vtus-a4-sheet" style="width:{a4_width_px}px;max-width:100%;min-height:{a4_min_height_px}px;font-size:{font_pt}pt;padding:{pad_top}px {pad_right}px {pad_bottom}px {pad_left}px;">
                {page_html}
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


# ----------------------------------------------------------------------
# Tìm kiếm web
# ----------------------------------------------------------------------
def _search_available() -> bool:
    return HAS_WEB_SEARCH or bool(getattr(brain, "SEARCH_API_KEY", ""))


def _should_auto_search_web(query: str) -> bool:
    if not _search_available():
        return False
    cleaned = (query or "").strip().lower()
    casual_short = {
        "ê", "hi", "hello", "chào", "xin chào", "alo", "ok", "oke", "ừ", "uh",
        "ờ", "hmm", "test", "cảm ơn", "thanks", "thank you",
    }
    if cleaned in casual_short or len(cleaned) <= 3:
        return False
    mode = str(getattr(brain, "WEB_SEARCH_MODE", "auto")).lower()
    if mode == "off":
        return False
    if mode == "always":
        return True
    needs = getattr(brain, "needs_web", None)
    if callable(needs) and needs(cleaned):
        return True
    return len(cleaned) <= 500 and bool(_EXTRA_WEB_RE.search(cleaned))


def _run_web_search(query: str) -> tuple[str, list[dict[str, str]], str]:
    try:
        if web_search is not None:
            fn = getattr(web_search, "search_web", None) or getattr(web_search, "search", None)
            if callable(fn):
                result = fn(query)
                if isinstance(result, dict):
                    if result.get("ok"):
                        context = str(result.get("context_text") or "").strip()
                        sources = [
                            s for s in (result.get("results") or []) if isinstance(s, dict)
                        ]
                        if context:
                            return context, sources, f"Đã lấy {len(sources) or 1} nguồn dữ liệu từ Internet"
                    err_msg = str(result.get("error") or "").strip()
                    if err_msg:
                        return "", [], f"Chưa lấy được dữ liệu Internet ({err_msg})"
                    return "", [], "Không tìm thấy dữ liệu Internet phù hợp"
                raw = str(result or "").strip()
                if raw:
                    return raw, [], "Đã lấy dữ liệu từ Internet"

        brain_fn = getattr(brain, "web_search", None)
        if callable(brain_fn):
            raw = str(brain_fn(query) or "").strip()
            if raw:
                return raw, [], "Đã lấy dữ liệu từ Internet"
        return "", [], "Chưa bật module tìm kiếm Internet"
    except Exception as exc:
        return "", [], f"Lỗi tra cứu Internet ({type(exc).__name__}: {exc})"


# ----------------------------------------------------------------------
# Chuẩn bị prompt
# ----------------------------------------------------------------------
def _prepare_prompt(
    user_prompt: str, doc_files: list | None = None
) -> tuple[str, str | None, list[dict[str, Any]]]:
    clean_q = (user_prompt or "").strip() or "Hãy phân tích nội dung tệp/ảnh được đính kèm."
    docs = [f for f in (doc_files or []) if f is not None]
    if not docs:
        return clean_q, None, []
    res = brain.build_enriched_prompt(clean_q, docs)
    if isinstance(res, tuple):
        if len(res) == 3:
            return res[0], res[1], list(res[2] or [])
        if len(res) == 2:
            return res[0], res[1], []
    return str(res), None, []


def _render_message_content(msg: dict, msg_key: str = "") -> None:
    if msg.get("web_note"):
        st.caption(f"🌐 {msg['web_note']}")
    content = msg.get("content") or ""
    if content:
        st.markdown(content)
    if msg.get("role") == "assistant":
        if msg.get("is_word") and content.strip():
            docx_bytes = markdown_to_docx_bytes(content)
            c_dl, c_prev = st.columns([1.4, 1.2])
            with c_dl:
                st.download_button(
                    label="📥 Tải file Word (.docx)",
                    data=docx_bytes,
                    file_name=make_docx_filename(extract_doc_title(content)),
                    mime="application/vnd.openxmlformats-officedocument.wordprocessingml.document",
                    key=f"dl_word_{msg_key or abs(hash(content))}",
                    type="primary",
                )
            with c_prev:
                if st.button("📄 Xem trên khung A4", key=f"prev_a4_{msg_key or abs(hash(content))}"):
                    _set_active_document(content)
                    st.rerun()
        total = msg.get("elapsed")
        first = msg.get("first_token")
        if isinstance(total, (int, float)):
            if isinstance(first, (int, float)):
                st.caption(f"⏱️ Bắt đầu trả lời sau {first:.1f}s · hoàn tất sau {total:.1f}s")
            else:
                st.caption(f"⏱️ Hoàn tất sau {total:.1f}s")


# ----------------------------------------------------------------------
# Chạy lượt trả lời ở LUỒNG NỀN, luồng chính vừa đếm giờ vừa vẽ chữ
# ----------------------------------------------------------------------
def _thinking_label(stage: str, seconds: float) -> str:
    return f"⏳ {stage}... **{seconds:.1f}s**"


def _start_worker(target) -> tuple[queue.Queue, threading.Event]:
    q: queue.Queue = queue.Queue()
    stop = threading.Event()

    def _run() -> None:
        try:
            target(q, stop)
        except Exception as exc:  # noqa: BLE001
            q.put(("error", exc))
        finally:
            q.put(("end", None))

    thread = threading.Thread(target=_run, daemon=True, name="vtus-llm")
    if add_script_run_ctx is not None and get_script_run_ctx is not None:
        try:
            add_script_run_ctx(thread, get_script_run_ctx())
        except Exception:  # noqa: BLE001
            pass
    thread.start()
    return q, stop


def _run_assistant_turn(
    session: dict,
    effective_prompt: str,
    raw_user_query: str,
    selected_model: str,
    long_term_memory: str,
    history_slice: list[dict],
    media_parts: list[dict[str, Any]] | None = None,
    is_word_request: bool = False,
    is_edit_doc: bool = False,
) -> None:
    temperature = float(st.session_state.get("temperature", 0.7))
    will_search = bool(raw_user_query) and _should_auto_search_web(raw_user_query)

    prompt_for_model = effective_prompt
    if is_edit_doc and st.session_state.get("active_doc_md"):
        prompt_for_model += (
            "\n\n[Hệ thống: Người dùng đang yêu cầu chỉnh sửa tài liệu Word hiện có bên dưới. "
            "Hãy trả về toàn bộ tài liệu đã cập nhật hoàn chỉnh bằng Markdown chuẩn (# tiêu đề, ## mục lớn, bảng nếu cần), "
            "KHÔNG từ chối và KHÔNG viết code Python tạo file.]\n\nTài liệu hiện tại:\n"
            f"{st.session_state.active_doc_md[:12000]}"
        )
    elif is_word_request:
        prompt_for_model += (
            "\n\n[Hệ thống: Ứng dụng đã hỗ trợ xuất trực tiếp file .docx cho người dùng. "
            "Hãy viết thẳng nội dung tài liệu hoàn chỉnh bằng Markdown rõ ràng (# tiêu đề, ## mục lớn, gạch đầu dòng), "
            "KHÔNG từ chối và KHÔNG viết code Python tạo file trừ khi người dùng hỏi cách lập trình.]"
        )

    def _work(q: queue.Queue, stop: threading.Event) -> None:
        search_context = ""
        search_sources: list[dict[str, str]] = []
        if will_search:
            search_context, search_sources, search_note = _run_web_search(raw_user_query)
            q.put(("note", search_note))
            if search_sources:
                q.put(("sources", search_sources))
            if stop.is_set():
                return
        q.put(("stage", "Đang suy nghĩ"))
        system_prompt = brain.build_system_instruction(
            long_term_memory=long_term_memory,
            search_context=search_context,
        )
        try:
            stream = brain.stream_reply(
                prompt=prompt_for_model,
                history=history_slice,
                model_name=selected_model,
                system_instruction=system_prompt,
                temperature=temperature,
                media_parts=media_parts or None,
                use_grounding=will_search,
            )
        except TypeError:
            stream = brain.stream_reply(
                prompt=prompt_for_model,
                history=history_slice,
                model_name=selected_model,
                system_instruction=system_prompt,
                temperature=temperature,
            )
        try:
            for chunk in stream:
                if stop.is_set():
                    break
                q.put(("chunk", chunk))
        finally:
            close = getattr(stream, "close", None)
            if callable(close):
                close()

    reply = ""
    error_text: str | None = None
    first_token: float | None = None
    text = ""
    worker_error: Exception | None = None
    collected_sources: list[dict[str, str]] = []
    web_note_text = ""

    with st.chat_message("assistant"):
        note_ph = st.empty()
        status_ph = st.empty()
        body_ph = st.empty()
        stage = "Đang tra cứu Internet" if will_search else "Đang suy nghĩ"
        started = time.monotonic()
        status_ph.markdown(_thinking_label(stage, 0.0))

        q, stop = _start_worker(_work)
        last_draw = 0.0
        try:
            while True:
                try:
                    kind, value = q.get(timeout=TIMER_TICK)
                except queue.Empty:
                    if first_token is None:
                        status_ph.markdown(_thinking_label(stage, time.monotonic() - started))
                    continue

                if kind == "chunk":
                    if first_token is None:
                        first_token = time.monotonic() - started
                        status_ph.empty()
                    text += value
                    now = time.monotonic()
                    if now - last_draw >= RENDER_INTERVAL:
                        body_ph.markdown(text + " ▌")
                        last_draw = now
                elif kind == "stage":
                    stage = value
                    if first_token is None:
                        status_ph.markdown(_thinking_label(stage, time.monotonic() - started))
                elif kind == "sources":
                    collected_sources = list(value or [])
                elif kind == "note":
                    web_note_text = str(value or "").strip()
                    if web_note_text:
                        note_ph.caption(f"🌐 {web_note_text}")
                elif kind == "error":
                    worker_error = value
                elif kind == "end":
                    break
        finally:
            stop.set()

        elapsed = time.monotonic() - started
        status_ph.empty()
        text = text.strip()

        if not text and worker_error is not None:
            error_text = f"Đã xảy ra lỗi khi gọi mô hình: {worker_error}"
            body_ph.markdown(error_text)
        elif not text:
            error_text = "Mô hình chưa trả về nội dung."
            body_ph.markdown(error_text)
        else:
            if collected_sources and "**Nguồn tham khảo:**" not in text:
                links_md = []
                for src in collected_sources[:4]:
                    s_title = (src.get("title") or "").strip()
                    s_url = (src.get("url") or "").strip()
                    if s_title and s_url:
                        links_md.append(f"- [{s_title}]({s_url})")
                if links_md:
                    text += "\n\n---\n**Nguồn tham khảo:**\n" + "\n".join(links_md)
            reply = text
            body_ph.markdown(reply)
            if worker_error is not None:
                note = f"Phản hồi bị ngắt giữa chừng: {worker_error}"
                st.warning(note)
                st.session_state.flash_notes.append(f"⚠️ {note}")

    if error_text is None and reply and not _is_error_message(reply):
        record: dict = {"role": "assistant", "content": reply, "elapsed": round(elapsed, 1)}
        if first_token is not None:
            record["first_token"] = round(first_token, 1)
        if web_note_text:
            record["web_note"] = web_note_text
        if is_word_request or is_edit_doc:
            record["is_word"] = True
            _set_active_document(reply)
        session["messages"].append(record)
        session["updated_at"] = datetime.now().isoformat(timespec="seconds")
        _save_session_record(session)
        st.session_state.last_error = None
        st.session_state.last_failed_prompt = None
    else:
        session["updated_at"] = datetime.now().isoformat(timespec="seconds")
        _save_session_record(session)
        st.session_state.last_failed_prompt = effective_prompt
        st.session_state.last_error = error_text or reply or "Không nhận được phản hồi."


# ----------------------------------------------------------------------
# Khởi tạo state
# ----------------------------------------------------------------------
if (
    not isinstance(st.session_state.get("sessions"), list)
    or "active_session_id" not in st.session_state
):
    loaded_sessions = _load_all_sessions()
    st.session_state.sessions, st.session_state.active_session_id = _ensure_startup_empty_session(
        loaded_sessions
    )

if "long_term_memory" not in st.session_state:
    mem = storage.load_memory() if hasattr(storage, "load_memory") else ""
    st.session_state.long_term_memory = str(mem or "").strip()

if "pending_prompt" not in st.session_state:
    st.session_state.pending_prompt = None

if "visible_suggestions" not in st.session_state:
    st.session_state.visible_suggestions = _pick_suggestions(4)

if "last_failed_prompt" not in st.session_state:
    st.session_state.last_failed_prompt = None

if "last_error" not in st.session_state:
    st.session_state.last_error = None

if "flash_notes" not in st.session_state:
    st.session_state.flash_notes = []

if "active_doc_md" not in st.session_state:
    st.session_state.active_doc_md = ""

if "active_doc_title" not in st.session_state:
    st.session_state.active_doc_title = ""

if "active_doc_docx" not in st.session_state:
    st.session_state.active_doc_docx = b""

if "preview_zoom" not in st.session_state:
    st.session_state.preview_zoom = 100

if "preview_page" not in st.session_state:
    st.session_state.preview_page = 1

if "show_right_preview" not in st.session_state:
    st.session_state.show_right_preview = True

current_session = next(
    (s for s in st.session_state.sessions if s["id"] == st.session_state.active_session_id),
    None,
)
if current_session is None:
    current_session = st.session_state.sessions[0]
    st.session_state.active_session_id = current_session["id"]


# ----------------------------------------------------------------------
# Sidebar trái
# ----------------------------------------------------------------------
with st.sidebar:
    st.title("⚡ VTUS AI")

    model_options = _get_clean_model_options()
    if "model_label" not in st.session_state or st.session_state.model_label not in model_options:
        st.session_state.model_label = next(iter(model_options.keys()))

    selected_label = st.selectbox(
        "Chọn mô hình AI",
        options=list(model_options.keys()),
        key="model_label",
    )
    selected_model = model_options[selected_label]

    has_key_fn = getattr(brain, "model_has_key", None)
    if callable(has_key_fn) and not has_key_fn(selected_model):
        st.warning("Chưa có API key cho nhà cung cấp này. VTUS AI sẽ tự chuyển sang model dự phòng.")

    with st.expander("🧠 Trí nhớ dài hạn", expanded=False):
        memory_input = st.text_area(
            "Ghi nhớ quy tắc / sở thích",
            value=st.session_state.long_term_memory,
            height=110,
            label_visibility="collapsed",
            placeholder="Nhập quy tắc hoặc sở thích cần AI ghi nhớ...",
        )
        if _wide(st.button, "Lưu trí nhớ"):
            st.session_state.long_term_memory = memory_input.strip()
            if hasattr(storage, "save_memory"):
                storage.save_memory(st.session_state.long_term_memory)
            st.success("Đã lưu trí nhớ dài hạn!")

    with st.expander("⚙️ Cài đặt nâng cao", expanded=False):
        st.slider(
            "Độ sáng tạo",
            min_value=0.0,
            max_value=1.2,
            value=0.7,
            step=0.1,
            key="temperature",
        )

    st.divider()

    if _wide(st.button, "➕ Cuộc trò chuyện mới"):
        existing_empty = next((s for s in st.session_state.sessions if not s.get("messages")), None)
        if existing_empty is not None:
            st.session_state.active_session_id = existing_empty["id"]
        else:
            new_sess = _create_new_session_record()
            st.session_state.sessions.insert(0, new_sess)
            st.session_state.active_session_id = new_sess["id"]
        st.session_state.last_failed_prompt = None
        st.session_state.last_error = None
        st.session_state.visible_suggestions = _pick_suggestions(
            4, exclude=st.session_state.visible_suggestions
        )
        st.rerun()

    st.caption("Phiên trò chuyện")
    for sess in list(st.session_state.sessions):
        sess_id = sess["id"]
        is_active = sess_id == current_session["id"]
        label_prefix = "▸ " if is_active else ""
        btn_label = f"{label_prefix}{sess['title']} ({len(sess['messages'])})"

        col_open, col_del = st.columns([0.82, 0.18], gap="small")
        with col_open:
            if _wide(
                st.button,
                btn_label,
                key=f"open_sess_{sess_id}",
                type="primary" if is_active else "secondary",
            ):
                if not is_active:
                    st.session_state.active_session_id = sess_id
                    st.session_state.last_failed_prompt = None
                    st.session_state.last_error = None
                    st.rerun()
        with col_del:
            if _wide(st.button, "🗑️", key=f"del_sess_{sess_id}", help="Xóa phiên này"):
                _delete_session_record(sess_id)
                remaining = [s for s in st.session_state.sessions if s["id"] != sess_id]
                if not remaining:
                    remaining = [_create_new_session_record()]
                st.session_state.sessions = remaining
                if st.session_state.active_session_id == sess_id:
                    st.session_state.active_session_id = st.session_state.sessions[0]["id"]
                    st.session_state.last_error = None
                    st.session_state.last_failed_prompt = None
                st.rerun()


# ----------------------------------------------------------------------
# Khu vực chính: Chat trái + Khung xem trước A4 phải
# ----------------------------------------------------------------------
top_head_col, top_toggle_col = st.columns([5.2, 1.3])
with top_head_col:
    st.header(current_session["title"] if current_session["messages"] else "VTUS AI")
with top_toggle_col:
    st.toggle("Khung A4 bên phải", key="show_right_preview")

if st.session_state.show_right_preview:
    chat_col, preview_col = st.columns([1.25, 1.0], gap="large")
else:
    chat_col = st.container()
    preview_col = None

with chat_col:
    for idx_msg, msg in enumerate(current_session["messages"]):
        with st.chat_message(msg["role"]):
            _render_message_content(msg, msg_key=f"{current_session['id']}_{idx_msg}")

    if st.session_state.flash_notes:
        for note in st.session_state.flash_notes:
            st.caption(note)
        st.session_state.flash_notes = []

    msgs = current_session["messages"]
    last_msg = msgs[-1] if msgs else None
    has_unanswered_user_or_failed = bool(
        last_msg
        and (
            last_msg.get("role") == "user"
            or (last_msg.get("role") == "assistant" and _is_error_message(last_msg.get("content") or ""))
        )
    )
    if has_unanswered_user_or_failed:
        if st.session_state.last_error:
            st.error(st.session_state.last_error)
        if st.button("🔁 Thử lại lượt cuối", key=f"retry_{current_session['id']}"):
            retry_prompt = st.session_state.last_failed_prompt
            if not retry_prompt:
                for m in reversed(msgs):
                    if m.get("role") == "user" and (m.get("content") or "").strip():
                        retry_prompt = m["content"].strip()
                        break
            if retry_prompt:
                st.session_state.last_failed_prompt = None
                st.session_state.last_error = None
                _run_assistant_turn(
                    session=current_session,
                    effective_prompt=retry_prompt,
                    raw_user_query=retry_prompt,
                    selected_model=selected_model,
                    long_term_memory=st.session_state.long_term_memory,
                    history_slice=_history_before_last_user(current_session["messages"]),
                    is_word_request=wants_word_file(retry_prompt),
                    is_edit_doc=bool(st.session_state.active_doc_md) and is_word_edit_request(retry_prompt),
                )
                st.rerun()

    if not current_session["messages"]:
        st.markdown('<div class="vtus-quick-wrap">', unsafe_allow_html=True)
        head_col, refresh_col = st.columns([0.78, 0.22])
        with head_col:
            st.caption("Gợi ý thực tế:")
        with refresh_col:
            if _wide(st.button, "🔄 Đổi", key="refresh_suggestions"):
                st.session_state.visible_suggestions = _pick_suggestions(
                    4, exclude=st.session_state.visible_suggestions
                )
                st.rerun()

        cols = st.columns(2)
        for idx, suggestion in enumerate(st.session_state.visible_suggestions):
            with cols[idx % 2]:
                if _wide(st.button, suggestion, key=f"quick_{idx}_{hash(suggestion)}"):
                    st.session_state.pending_prompt = suggestion
                    st.rerun()
        st.markdown("</div>", unsafe_allow_html=True)

    # --- Ô nhập chat ---------------------------------------------------
    try:
        raw_chat_input = st.chat_input(
            "Nhập câu hỏi hoặc đính kèm tài liệu/ảnh (PDF, Word, Excel, CSV, TXT, PNG, JPG) cho VTUS AI...",
            accept_file="multiple",
            file_type=ALLOWED_UPLOAD_TYPES,
        )
    except TypeError:
        raw_chat_input = st.chat_input("Nhập câu hỏi cho VTUS AI...")

    typed_prompt = ""
    attached_docs: list = []
    if raw_chat_input is not None:
        if hasattr(raw_chat_input, "text"):
            typed_prompt = (raw_chat_input.text or "").strip()
            attached_docs = list(getattr(raw_chat_input, "files", None) or [])
        else:
            typed_prompt = str(raw_chat_input).strip()

    popped_suggestion = st.session_state.pop("pending_prompt", None) or ""
    user_prompt = typed_prompt or popped_suggestion

    if user_prompt or attached_docs:
        st.session_state.pending_prompt = None
        st.session_state.last_failed_prompt = None
        st.session_state.last_error = None

        base_query = user_prompt
        if attached_docs and not user_prompt:
            names = ", ".join(f"'{d.name}'" for d in attached_docs)
            base_query = f"Hãy tóm tắt và phân tích nội dung tài liệu {names}."

        display_text = base_query
        missing_names = [d.name for d in attached_docs if d.name not in display_text]
        if missing_names:
            listed = ", ".join(f"`{n}`" for n in missing_names)
            display_text = f"{display_text}\n\n📎 Tệp đính kèm: {listed}"

        if not current_session["messages"]:
            current_session["title"] = _make_session_title(display_text)

        user_msg_record: dict = {"role": "user", "content": display_text}
        current_session["messages"].append(user_msg_record)
        current_session["updated_at"] = datetime.now().isoformat(timespec="seconds")
        _save_session_record(current_session)

        with st.chat_message("user"):
            _render_message_content(user_msg_record)

        if attached_docs:
            with st.spinner("Đang đọc tài liệu/hình ảnh..."):
                effective_prompt, file_status, media_parts = _prepare_prompt(base_query, attached_docs)
        else:
            effective_prompt, file_status, media_parts = _prepare_prompt(base_query, None)
        if file_status:
            st.session_state.flash_notes.append(f"📎 {file_status}")

        has_active_doc = bool(st.session_state.active_doc_md)
        want_word = wants_word_file(base_query)
        edit_word = has_active_doc and is_word_edit_request(base_query)

        _run_assistant_turn(
            session=current_session,
            effective_prompt=effective_prompt,
            raw_user_query=user_prompt,
            selected_model=selected_model,
            long_term_memory=st.session_state.long_term_memory,
            history_slice=_history_before_last_user(current_session["messages"]),
            media_parts=media_parts,
            is_word_request=want_word,
            is_edit_doc=edit_word,
        )
        st.rerun()

if preview_col is not None:
    with preview_col:
        _render_right_a4_panel()
