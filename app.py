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
from modules.word_exporter import markdown_to_docx_bytes, wants_word_file

# --- Gắn ngữ cảnh Streamlit cho luồng nền (tùy phiên bản; thiếu thì bỏ qua) ---
try:
    from streamlit.runtime.scriptrunner import add_script_run_ctx, get_script_run_ctx
except Exception:  # noqa: BLE001
    add_script_run_ctx = None  # type: ignore[assignment]
    get_script_run_ctx = None  # type: ignore[assignment]

# --- Module tìm kiếm web (tùy chọn) ------------------------------------------
web_search = None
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

ALLOWED_UPLOAD_TYPES = ["pdf", "docx", "doc", "csv", "xlsx", "xls", "txt"]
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
    .vtus-doc-toolbar {
        background: #2b2d31;
        border: 1px solid #3f4248;
        border-radius: 10px 10px 0 0;
        padding: 10px 16px;
        color: #f3f4f6;
        display: flex;
        align-items: center;
        justify-content: space-between;
        font-size: 0.92rem;
    }
    .vtus-doc-subbar {
        background: #232529;
        border-left: 1px solid #3f4248;
        border-right: 1px solid #3f4248;
        padding: 6px 16px;
        color: #cbd5e1;
        font-size: 0.82rem;
        display: flex;
        align-items: center;
        justify-content: space-between;
    }
    .vtus-doc-desk {
        background: #1c1e22;
        border: 1px solid #3f4248;
        border-top: none;
        border-radius: 0 0 10px 10px;
        padding: 20px;
        max-height: 76vh;
        overflow-y: auto;
    }
    .vtus-doc-page {
        background: #ffffff;
        color: #1f2937;
        border-radius: 4px;
        padding: 36px 40px;
        box-shadow: 0 10px 28px rgba(0, 0, 0, 0.35);
        font-family: "Times New Roman", Georgia, serif;
        font-size: 15px;
        line-height: 1.65;
    }
    .vtus-doc-page h1 {
        color: #0f172a;
        font-size: 1.45rem;
        margin: 0 0 12px 0;
        border-bottom: 1.5px solid #cbd5e1;
        padding-bottom: 6px;
    }
    .vtus-doc-page h2 {
        color: #1e3a8a;
        font-size: 1.18rem;
        margin: 20px 0 8px 0;
    }
    .vtus-doc-page h3 {
        color: #1e293b;
        font-size: 1.04rem;
        margin: 14px 0 6px 0;
    }
    .vtus-doc-page p, .vtus-doc-page li {
        color: #1f2937;
        margin: 4px 0;
    }
    .vtus-doc-page ul, .vtus-doc-page ol {
        padding-left: 22px;
        margin: 6px 0 12px 0;
    }
    .vtus-doc-page table {
        width: 100%;
        border-collapse: collapse;
        margin: 12px 0 16px 0;
        font-size: 0.92rem;
    }
    .vtus-doc-page th, .vtus-doc-page td {
        border: 1px solid #94a3b8;
        padding: 7px 10px;
        text-align: left;
        color: #111827;
    }
    .vtus-doc-page th {
        background: #f1f5f9;
        font-weight: 700;
    }
    .vtus-doc-page mark.vtus-hl {
        background: #fef08a;
        color: #111827;
        padding: 1px 4px;
        border-radius: 2px;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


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
        {"Groq 20B (Fast)": "groq:openai/gpt-oss-20b"},
    )
    return {_clean_model_label(k): v for k, v in raw_options.items()}


# ----------------------------------------------------------------------
# Phiên trò chuyện & Trang tài liệu Word bên phải
# ----------------------------------------------------------------------
def _extract_doc_title(content: str) -> str:
    for line in (content or "").splitlines():
        cleaned = re.sub(r"^#+\s*", "", line).replace("**", "").strip()
        if cleaned:
            return cleaned[:75]
    return "Tai_lieu_VTUS_AI.docx"


def _make_docx_filename(title: str) -> str:
    ascii_only = re.sub(r"[^A-Za-z0-9]+", "_", title).strip("_")
    return f"{ascii_only[:40] or 'VTUS_AI_Document'}.docx"


def _open_word_canvas(content: str) -> None:
    title = _extract_doc_title(content)
    st.session_state["word_canvas"] = {
        "title": title,
        "filename": _make_docx_filename(title),
        "content": content,
    }


def _format_inline_html(raw_text: str) -> str:
    escaped = html.escape(raw_text or "")
    escaped = re.sub(r"\*\*(.+?)\*\*", r"<strong>\1</strong>", escaped)
    escaped = re.sub(r"\*(.+?)\*", r"<em>\1</em>", escaped)
    escaped = re.sub(r"\[([^\]]{1,60})\]", r'<mark class="vtus-hl">[\1]</mark>', escaped)
    return escaped


def _markdown_to_word_page_html(md_text: str) -> str:
    lines = (md_text or "").splitlines()
    out: list[str] = []
    in_ul = False
    in_ol = False
    table_rows: list[list[str]] = []

    def _flush_lists() -> None:
        nonlocal in_ul, in_ol
        if in_ul:
            out.append("</ul>")
            in_ul = False
        if in_ol:
            out.append("</ol>")
            in_ol = False

    def _flush_table() -> None:
        nonlocal table_rows
        if not table_rows:
            return
        _flush_lists()
        out.append("<table>")
        for idx, cells in enumerate(table_rows):
            tag = "th" if idx == 0 else "td"
            row_html = "".join(f"<{tag}>{_format_inline_html(c)}</{tag}>" for c in cells)
            out.append(f"<tr>{row_html}</tr>")
        out.append("</table>")
        table_rows = []

    for raw in lines:
        line = raw.strip()
        if not line:
            _flush_table()
            _flush_lists()
            continue

        if line.startswith("|") and line.endswith("|"):
            inner = line[1:-1].strip()
            cells = [c.strip() for c in inner.split("|")]
            if all(re.fullmatch(r"[:\-\s]+", c or "") for c in cells):
                continue
            table_rows.append(cells)
            continue

        _flush_table()

        if line.startswith("### "):
            _flush_lists()
            out.append(f"<h3>{_format_inline_html(line[4:])}</h3>")
        elif line.startswith("## "):
            _flush_lists()
            out.append(f"<h2>{_format_inline_html(line[3:])}</h2>")
        elif line.startswith("# "):
            _flush_lists()
            out.append(f"<h1>{_format_inline_html(line[2:])}</h1>")
        elif re.match(r"^[-*•]\s+", line):
            if in_ol:
                out.append("</ol>")
                in_ol = False
            if not in_ul:
                out.append("<ul>")
                in_ul = True
            item_text = re.sub(r"^[-*•]\s+", "", line)
            out.append(f"<li>{_format_inline_html(item_text)}</li>")
        elif re.match(r"^\d+\.\s+", line):
            if in_ul:
                out.append("</ul>")
                in_ul = False
            if not in_ol:
                out.append("<ol>")
                in_ol = True
            item_text = re.sub(r"^\d+\.\s+", "", line)
            out.append(f"<li>{_format_inline_html(item_text)}</li>")
        elif line == "---":
            _flush_lists()
            out.append("<hr style='border:none;border-top:1px solid #cbd5e1;margin:14px 0;'>")
        else:
            _flush_lists()
            out.append(f"<p>{_format_inline_html(line)}</p>")

    _flush_table()
    _flush_lists()
    return "\n".join(out) if out else "<p>Nội dung tài liệu trống.</p>"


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
            raw_res = brain_fn(query)
            if isinstance(raw_res, tuple):
                raw_res = raw_res[0]
            raw = str(raw_res or "").strip()
            if raw:
                return raw, [], "Đã lấy dữ liệu từ Internet"
        return "", [], "Chưa bật module tìm kiếm Internet"
    except Exception as exc:
        return "", [], f"Lỗi tra cứu Internet ({type(exc).__name__}: {exc})"


# ----------------------------------------------------------------------
# Chuẩn bị prompt & hiển thị nội dung
# ----------------------------------------------------------------------
def _prepare_prompt(user_prompt: str, doc_files: list | None = None) -> tuple[str, str | None]:
    clean_q = (user_prompt or "").strip() or "Hãy tóm tắt nội dung tệp được đính kèm."
    docs = [f for f in (doc_files or []) if f is not None]
    if not docs:
        return clean_q, None
    res = brain.build_enriched_prompt(clean_q, docs)
    if isinstance(res, tuple):
        return str(res[0] or clean_q), (str(res[1]) if res[1] else None)
    return str(res or clean_q), None


def _render_message_content(msg: dict, msg_key: str = "") -> None:
    if msg.get("web_note"):
        st.caption(f"🌐 {msg['web_note']}")
    content = msg.get("content") or ""
    is_word_msg = bool(msg.get("role") == "assistant" and msg.get("is_word") and content.strip())

    if is_word_msg:
        doc_title = _extract_doc_title(content)
        st.markdown(f"Tôi đã soạn xong bản tài liệu Word: **{doc_title}**.")
        if st.button("📄 Xem trang Word", key=f"open_word_{msg_key or abs(hash(content))}"):
            _open_word_canvas(content)
            st.rerun()
    elif content:
        st.markdown(content)

    if msg.get("role") == "assistant":
        total = msg.get("elapsed")
        first = msg.get("first_token")
        if isinstance(total, (int, float)):
            if isinstance(first, (int, float)):
                st.caption(f"⏱️ Bắt đầu trả lời sau {first:.1f}s · hoàn tất sau {total:.1f}s")
            else:
                st.caption(f"⏱️ Hoàn tất sau {total:.1f}s")


def _render_right_word_column() -> None:
    canvas = st.session_state.get("word_canvas")
    if not isinstance(canvas, dict) or not (canvas.get("content") or "").strip():
        return

    doc_title = canvas.get("title") or "Tài liệu Word"
    filename = canvas.get("filename") or _make_docx_filename(doc_title)
    doc_content = canvas["content"]
    docx_bytes = markdown_to_docx_bytes(doc_content)
    page_html = _markdown_to_word_page_html(doc_content)

    st.markdown(
        f"""
        <div class="vtus-doc-toolbar">
            <span>📄 <strong>{html.escape(filename)}</strong></span>
            <span style="color:#9ca3af;font-size:0.8rem;">Bản xem trước (chưa tải)</span>
        </div>
        <div class="vtus-doc-subbar">
            <span><strong>Word</strong> · Chế độ xem trang tài liệu</span>
            <span>{html.escape(doc_title[:48])}</span>
        </div>
        """,
        unsafe_allow_html=True,
    )

    act_dl, act_close = st.columns([0.78, 0.22])
    with act_dl:
        _wide(
            st.download_button,
            label=f"📥 Tải xuống {filename}",
            data=docx_bytes,
            file_name=filename,
            mime="application/vnd.openxmlformats-officedocument.wordprocessingml.document",
            key="canvas_word_download_btn",
            type="primary",
        )
    with act_close:
        if _wide(st.button, "✕ Đóng", key="canvas_word_close_btn"):
            st.session_state["word_canvas"] = None
            st.rerun()

    st.markdown(
        f"""
        <div class="vtus-doc-desk">
            <div class="vtus-doc-page">
                {page_html}
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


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
) -> None:
    temperature = float(st.session_state.get("temperature", 0.7))
    will_search = bool(raw_user_query) and _should_auto_search_web(raw_user_query)
    is_word_request = wants_word_file(raw_user_query)

    prompt_for_model = effective_prompt
    if is_word_request:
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
            if is_word_request:
                _open_word_canvas(reply)
                body_ph.markdown(
                    f"Tôi đã soạn xong bản tài liệu Word: **{_extract_doc_title(reply)}** (mở ở trang bên phải)."
                )
            else:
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
        if is_word_request:
            record["is_word"] = True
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

if "word_canvas" not in st.session_state:
    st.session_state.word_canvas = None

current_session = next(
    (s for s in st.session_state.sessions if s["id"] == st.session_state.active_session_id),
    None,
)
if current_session is None:
    current_session = st.session_state.sessions[0]
    st.session_state.active_session_id = current_session["id"]


# ----------------------------------------------------------------------
# Sidebar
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
        st.session_state.word_canvas = None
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
                    st.session_state.word_canvas = None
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
                    st.session_state.word_canvas = None
                    st.session_state.last_error = None
                    st.session_state.last_failed_prompt = None
                st.rerun()


# ----------------------------------------------------------------------
# Khu vực chính: Cột chat (trái) + Trang tài liệu Word nền trắng (phải)
# ----------------------------------------------------------------------
has_canvas = bool(
    isinstance(st.session_state.get("word_canvas"), dict)
    and (st.session_state["word_canvas"].get("content") or "").strip()
)

if has_canvas:
    chat_col, doc_col = st.columns([0.42, 0.58], gap="large")
else:
    chat_col = st.container()
    doc_col = None

with chat_col:
    st.header(current_session["title"] if current_session["messages"] else "VTUS AI")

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

    # --- Ô nhập chat -------------------------------------------------------
    try:
        raw_chat_input = st.chat_input(
            "Nhập câu hỏi hoặc đính kèm tài liệu (PDF, Word, Excel, CSV, TXT) cho VTUS AI...",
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
            with st.spinner("Đang đọc tài liệu..."):
                effective_prompt, file_status = _prepare_prompt(base_query, attached_docs)
        else:
            effective_prompt, file_status = _prepare_prompt(base_query, None)
        if file_status:
            st.session_state.flash_notes.append(f"📎 {file_status}")

        _run_assistant_turn(
            session=current_session,
            effective_prompt=effective_prompt,
            raw_user_query=user_prompt,
            selected_model=selected_model,
            long_term_memory=st.session_state.long_term_memory,
            history_slice=_history_before_last_user(current_session["messages"]),
        )
        st.rerun()

if doc_col is not None:
    with doc_col:
        _render_right_word_column()
