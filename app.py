from __future__ import annotations

import base64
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
import streamlit.components.v1 as components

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
    .vtus-doc-header {
        background: #22252a;
        border: 1px solid #383c42;
        border-radius: 10px;
        padding: 10px 14px;
        margin-bottom: 8px;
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
# Đồng bộ Document Preview Sidebar (st.session_state)
# ----------------------------------------------------------------------
def _sync_word_document(markdown_content: str, version_num: int = 1) -> dict[str, Any]:
    clean_md = (markdown_content or "").strip()
    title = extract_doc_title(clean_md)
    filename = make_docx_filename(title)
    docx_bytes = markdown_to_docx_bytes(clean_md, doc_title=title)
    preview_info = docx_bytes_to_preview_html(docx_bytes)
    doc_state = {
        "open": True,
        "fullscreen": False,
        "title": title,
        "filename": filename,
        "markdown": clean_md,
        "docx_bytes": docx_bytes,
        "preview_html": preview_info["html"],
        "engine": preview_info["engine"],
        "version": version_num,
    }
    st.session_state["doc_preview"] = doc_state
    return doc_state


def _open_existing_word_message(msg: dict) -> None:
    content = (msg.get("content") or "").strip()
    if not content:
        return
    prev = st.session_state.get("doc_preview") or {}
    next_ver = int(prev.get("version") or 0) + 1
    _sync_word_document(content, version_num=next_ver)


def _get_latest_word_content_in_session(session: dict) -> str:
    for m in reversed(session.get("messages") or []):
        if m.get("role") == "assistant" and m.get("is_word") and (m.get("content") or "").strip():
            return str(m["content"]).strip()
    return ""


# ----------------------------------------------------------------------
# Phiên trò chuyện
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
# Chuẩn bị prompt & hiển thị tin nhắn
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
        doc_title = extract_doc_title(content)
        st.markdown(f"📄 Đã cập nhật tài liệu Word: **{doc_title}** (xem bản A4 tại Sidebar bên phải).")
        if st.button("📖 Mở Document Preview", key=f"open_word_{msg_key or abs(hash(content))}"):
            _open_existing_word_message(msg)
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


# ----------------------------------------------------------------------
# Document Preview Sidebar (Khổ A4, chuyển trang, zoom, fullscreen, PDF/DOCX)
# ----------------------------------------------------------------------
def _build_a4_viewer_component_html(doc_state: dict[str, Any]) -> str:
    body_html = str(doc_state.get("preview_html") or "<p>Không có nội dung.</p>")
    title = html.escape(str(doc_state.get("title") or "Tài liệu Word"))
    filename = html.escape(str(doc_state.get("filename") or "VTUS_AI_Document.docx"))
    docx_bytes = doc_state.get("docx_bytes") or b""
    b64_docx = base64.b64encode(docx_bytes).decode("ascii") if docx_bytes else ""
    version_num = int(doc_state.get("version") or 1)

    return f"""<!DOCTYPE html>
<html lang="vi">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<style>
  * {{ box-sizing: border-box; }}
  body {{
    margin: 0;
    padding: 0;
    background: #181a1f;
    color: #e5e7eb;
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
  }}
  .doc-shell {{
    display: flex;
    flex-direction: column;
    height: 100vh;
    background: #181a1f;
  }}
  .doc-toolbar {{
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    justify-content: space-between;
    gap: 8px;
    padding: 8px 12px;
    background: #252830;
    border-bottom: 1px solid #383d48;
  }}
  .doc-meta {{
    display: flex;
    align-items: center;
    gap: 8px;
    min-width: 0;
  }}
  .doc-title {{
    font-weight: 600;
    font-size: 13px;
    white-space: nowrap;
    overflow: hidden;
    text-overflow: ellipsis;
    max-width: 240px;
  }}
  .doc-badge {{
    font-size: 11px;
    padding: 2px 6px;
    border-radius: 999px;
    background: #334155;
    color: #e2e8f0;
  }}
  .doc-controls {{
    display: flex;
    align-items: center;
    gap: 6px;
    flex-wrap: wrap;
  }}
  .btn {{
    background: #323640;
    color: #f3f4f6;
    border: 1px solid #474d59;
    border-radius: 6px;
    padding: 4px 9px;
    font-size: 12px;
    cursor: pointer;
    line-height: 1.2;
  }}
  .btn:hover {{ background: #3f4451; }}
  .btn-primary {{
    background: #2563eb;
    border-color: #3b82f6;
    color: #ffffff;
    font-weight: 600;
  }}
  .btn-primary:hover {{ background: #1d4ed8; }}
  .page-nav {{
    display: flex;
    align-items: center;
    gap: 4px;
    font-size: 12px;
    color: #cbd5e1;
  }}
  .page-nav select {{
    background: #181a1f;
    color: #f8fafc;
    border: 1px solid #474d59;
    border-radius: 5px;
    padding: 2px 6px;
    font-size: 12px;
  }}
  .desk-scroll {{
    flex: 1;
    overflow-y: auto;
    overflow-x: auto;
    padding: 18px 14px 32px 14px;
    display: flex;
    flex-direction: column;
    align-items: center;
    gap: 20px;
  }}
  .zoom-wrap {{
    transform-origin: top center;
    display: flex;
    flex-direction: column;
    align-items: center;
    gap: 20px;
  }}
  /* Khổ giấy A4 chuẩn (210mm x 297mm) với căn lề giống Word */
  .a4-page {{
    position: relative;
    width: 210mm;
    min-height: 297mm;
    background: #ffffff;
    color: #111827;
    padding: 25mm 20mm 25mm 30mm;
    box-shadow: 0 12px 32px rgba(0, 0, 0, 0.45);
    border-radius: 2px;
    font-family: "Times New Roman", Times, serif;
    font-size: 12pt;
    line-height: 1.5;
  }}
  .a4-page h1 {{
    font-size: 16pt;
    color: #0f172a;
    text-align: center;
    margin: 0 0 14pt 0;
    border-bottom: 1px solid #cbd5e1;
    padding-bottom: 6pt;
  }}
  .a4-page h2 {{
    font-size: 13.5pt;
    color: #1e3a8a;
    margin: 14pt 0 6pt 0;
  }}
  .a4-page h3 {{
    font-size: 12.5pt;
    color: #1e293b;
    margin: 10pt 0 4pt 0;
  }}
  .a4-page p, .a4-page li {{
    margin: 0 0 6pt 0;
    color: #111827;
  }}
  .a4-page ul, .a4-page ol {{
    margin: 4pt 0 10pt 0;
    padding-left: 22pt;
  }}
  .a4-page table {{
    width: 100%;
    border-collapse: collapse;
    margin: 10pt 0 14pt 0;
    font-size: 10.5pt;
  }}
  .a4-page th, .a4-page td {{
    border: 1px solid #64748b;
    padding: 5pt 8pt;
    text-align: left;
    color: #111827;
  }}
  .a4-page th {{
    background: #e2e8f0;
    font-weight: 700;
  }}
  .a4-page img {{
    max-width: 100%;
    height: auto;
    display: block;
    margin: 8pt auto;
  }}
  .page-number-badge {{
    position: absolute;
    bottom: 10mm;
    right: 20mm;
    font-size: 9.5pt;
    color: #64748b;
    font-family: "Times New Roman", Times, serif;
  }}
  #source-buffer {{ display: none; }}

  @media (max-width: 768px) {{
    .doc-toolbar {{ padding: 6px 8px; }}
    .doc-title {{ max-width: 150px; font-size: 12px; }}
    .a4-page {{
      width: 100%;
      min-height: auto;
      padding: 18px 16px 36px 16px;
      font-size: 11pt;
    }}
  }}

  @media print {{
    body {{ background: #ffffff; }}
    .doc-toolbar {{ display: none !important; }}
    .desk-scroll {{ padding: 0; overflow: visible; gap: 0; }}
    .zoom-wrap {{ transform: none !important; gap: 0; }}
    .a4-page {{
      box-shadow: none;
      margin: 0;
      page-break-after: always;
    }}
    .a4-page:last-child {{ page-break-after: auto; }}
  }}
</style>
</head>
<body>
<div class="doc-shell" id="docShell">
  <div class="doc-toolbar">
    <div class="doc-meta">
      <span>📄</span>
      <span class="doc-title" title="{title}">{filename}</span>
      <span class="doc-badge">v{version_num}</span>
    </div>
    <div class="doc-controls">
      <div class="page-nav">
        <button class="btn" type="button" onclick="prevPage()" title="Trang trước">◀</button>
        <select id="pageSelect" onchange="goToPage(this.value)"></select>
        <span id="pageCountLabel">/ 1</span>
        <button class="btn" type="button" onclick="nextPage()" title="Trang sau">▶</button>
      </div>
      <button class="btn" type="button" onclick="changeZoom(-0.1)" title="Thu nhỏ">−</button>
      <span id="zoomLabel" style="font-size:12px;min-width:38px;text-align:center;">85%</span>
      <button class="btn" type="button" onclick="changeZoom(0.1)" title="Phóng to">+</button>
      <button class="btn" type="button" onclick="toggleFullscreen()" title="Toàn màn hình">⛶</button>
      <button class="btn" type="button" onclick="exportPdf()" title="Xuất / In PDF">🖨️ PDF</button>
      <button class="btn btn-primary" type="button" onclick="downloadDocx()">📥 DOCX</button>
    </div>
  </div>
  <div class="desk-scroll" id="deskScroll">
    <div class="zoom-wrap" id="zoomWrap">
      <div id="pagesContainer"></div>
    </div>
  </div>
</div>

<div id="source-buffer">{body_html}</div>

<script>
  const B64_DOCX = "{b64_docx}";
  const DOWNLOAD_NAME = "{filename}";
  let currentZoom = window.innerWidth <= 768 ? 1.0 : 0.85;
  let totalPages = 1;

  function downloadDocx() {{
    if (!B64_DOCX) return;
    const bin = atob(B64_DOCX);
    const bytes = new Uint8Array(bin.length);
    for (let i = 0; i < bin.length; i++) bytes[i] = bin.charCodeAt(i);
    const blob = new Blob([bytes], {{
      type: "application/vnd.openxmlformats-officedocument.wordprocessingml.document"
    }});
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = DOWNLOAD_NAME;
    document.body.appendChild(a);
    a.click();
    a.remove();
    setTimeout(() => URL.revokeObjectURL(url), 1500);
  }}

  function exportPdf() {{
    window.print();
  }}

  function toggleFullscreen() {{
    const el = document.getElementById("docShell");
    if (!document.fullscreenElement && el && el.requestFullscreen) {{
      el.requestFullscreen().catch(() => {{}});
    }} else if (document.exitFullscreen) {{
      document.exitFullscreen().catch(() => {{}});
    }}
  }}

  function applyZoom() {{
    const wrap = document.getElementById("zoomWrap");
    const lbl = document.getElementById("zoomLabel");
    if (window.innerWidth <= 768) {{
      wrap.style.transform = "none";
      lbl.textContent = Math.round(currentZoom * 100) + "%";
      return;
    }}
    wrap.style.transform = "scale(" + currentZoom.toFixed(2) + ")";
    lbl.textContent = Math.round(currentZoom * 100) + "%";
  }}

  function changeZoom(delta) {{
    currentZoom = Math.min(1.35, Math.max(0.65, currentZoom + delta));
    applyZoom();
  }}

  function makePageElement(pageIdx) {{
    const page = document.createElement("div");
    page.className = "a4-page";
    page.dataset.page = String(pageIdx);
    const badge = document.createElement("div");
    badge.className = "page-number-badge";
    badge.textContent = "Trang " + pageIdx;
    page.appendChild(badge);
    return page;
  }}

  function paginateIntoA4() {{
    const src = document.getElementById("source-buffer");
    const container = document.getElementById("pagesContainer");
    const select = document.getElementById("pageSelect");
    const countLbl = document.getElementById("pageCountLabel");
    container.innerHTML = "";
    select.innerHTML = "";

    const blocks = Array.from(src.children);
    if (!blocks.length && (src.textContent || "").trim()) {{
      const p = document.createElement("p");
      p.textContent = src.textContent.trim();
      blocks.push(p);
    }}

    const maxPageHeight = window.innerWidth <= 768 ? 999999 : 1040;
    let pageNum = 1;
    let currentPage = makePageElement(pageNum);
    container.appendChild(currentPage);

    for (const node of blocks) {{
      const clone = node.cloneNode(true);
      const badge = currentPage.querySelector(".page-number-badge");
      currentPage.insertBefore(clone, badge);

      if (window.innerWidth > 768 && currentPage.scrollHeight > maxPageHeight && currentPage.children.length > 2) {{
        currentPage.removeChild(clone);
        pageNum += 1;
        currentPage = makePageElement(pageNum);
        currentPage.insertBefore(clone, currentPage.querySelector(".page-number-badge"));
        container.appendChild(currentPage);
      }}
    }}

    totalPages = pageNum;
    countLbl.textContent = "/ " + totalPages;
    for (let i = 1; i <= totalPages; i++) {{
      const opt = document.createElement("option");
      opt.value = String(i);
      opt.textContent = "Trang " + i;
      select.appendChild(opt);
    }}
    applyZoom();
  }}

  function goToPage(pNum) {{
    const target = document.querySelector('.a4-page[data-page="' + pNum + '"]');
    if (target) {{
      target.scrollIntoView({{ behavior: "smooth", block: "start" }});
    }}
  }}

  function prevPage() {{
    const sel = document.getElementById("pageSelect");
    const cur = parseInt(sel.value || "1", 10);
    if (cur > 1) {{
      sel.value = String(cur - 1);
      goToPage(cur - 1);
    }}
  }}

  function nextPage() {{
    const sel = document.getElementById("pageSelect");
    const cur = parseInt(sel.value || "1", 10);
    if (cur < totalPages) {{
      sel.value = String(cur + 1);
      goToPage(cur + 1);
    }}
  }}

  window.addEventListener("load", paginateIntoA4);
  window.addEventListener("resize", paginateIntoA4);
</script>
</body>
</html>"""


def _render_document_preview_sidebar() -> None:
    doc_state = st.session_state.get("doc_preview")
    if not isinstance(doc_state, dict) or not doc_state.get("open"):
        return
    if not (doc_state.get("markdown") or "").strip():
        return

    is_fs = bool(doc_state.get("fullscreen"))
    with st.container(border=True):
        c_info, c_fs, c_close = st.columns([0.66, 0.18, 0.16], vertical_alignment="center")
        with c_info:
            st.markdown(f"**Document Preview** · `{doc_state.get('filename')}`")
        with c_fs:
            fs_label = "⤢ Thu nhỏ" if is_fs else "⛶ Toàn màn hình"
            if _wide(st.button, fs_label, key="doc_sidebar_toggle_fs"):
                doc_state["fullscreen"] = not is_fs
                st.session_state["doc_preview"] = doc_state
                st.rerun()
        with c_close:
            if _wide(st.button, "✕ Đóng", key="doc_sidebar_close_btn"):
                doc_state["open"] = False
                doc_state["fullscreen"] = False
                st.session_state["doc_preview"] = doc_state
                st.rerun()

        viewer_html = _build_a4_viewer_component_html(doc_state)
        height_px = 860 if is_fs else 740
        components.html(viewer_html, height=height_px, scrolling=True)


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
    existing_doc_md = _get_latest_word_content_in_session(session)
    is_word_request = wants_word_file(raw_user_query, has_active_doc=bool(existing_doc_md))
    is_edit_doc = bool(is_word_request and existing_doc_md and is_word_edit_request(raw_user_query))

    prompt_for_model = effective_prompt
    if is_edit_doc:
        prompt_for_model = (
            f"{existing_doc_md}\n\n"
            "---\n"
            f"Yêu cầu chỉnh sửa tài liệu Word hiện tại: {raw_user_query}\n"
            "[Hệ thống: Hãy xuất lại TOÀN BỘ tài liệu Word hoàn chỉnh sau khi đã áp dụng chỉnh sửa "
            "bằng Markdown rõ ràng (# tiêu đề, ## mục lớn, gạch đầu dòng, bảng biểu). "
            "KHÔNG giải thích lan man và KHÔNG viết code Python tạo file.]"
        )
    elif is_word_request:
        prompt_for_model += (
            "\n\n[Hệ thống: Ứng dụng đã hỗ trợ xuất trực tiếp file .docx và xem trước trang A4 cho người dùng. "
            "Hãy viết thẳng nội dung tài liệu hoàn chỉnh bằng Markdown rõ ràng (# tiêu đề, ## mục lớn, gạch đầu dòng, bảng biểu), "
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
                prev_doc = st.session_state.get("doc_preview") or {}
                next_ver = int(prev_doc.get("version") or 0) + 1
                synced = _sync_word_document(reply, version_num=next_ver)
                action_txt = "Đã cập nhật bản chỉnh sửa" if is_edit_doc else "Đã tạo tài liệu Word"
                body_ph.markdown(
                    f"📄 {action_txt}: **{synced['title']}** (đã mở **Document Preview Sidebar**)."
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

if "doc_preview" not in st.session_state:
    st.session_state.doc_preview = {
        "open": False,
        "fullscreen": False,
        "title": "",
        "filename": "VTUS_AI_Document.docx",
        "markdown": "",
        "docx_bytes": b"",
        "preview_html": "",
        "engine": "mammoth",
        "version": 0,
    }

current_session = next(
    (s for s in st.session_state.sessions if s["id"] == st.session_state.active_session_id),
    None,
)
if current_session is None:
    current_session = st.session_state.sessions[0]
    st.session_state.active_session_id = current_session["id"]


# ----------------------------------------------------------------------
# Sidebar (Phiên trò chuyện & cấu hình)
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
        st.session_state.doc_preview["open"] = False
        st.session_state.doc_preview["fullscreen"] = False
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
                    st.session_state.doc_preview["open"] = False
                    st.session_state.doc_preview["fullscreen"] = False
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
                    st.session_state.doc_preview["open"] = False
                    st.session_state.doc_preview["fullscreen"] = False
                    st.session_state.last_error = None
                    st.session_state.last_failed_prompt = None
                st.rerun()


# ----------------------------------------------------------------------
# Khu vực chính: Chat (trái) + Document Preview Sidebar (phải)
# ----------------------------------------------------------------------
doc_state = st.session_state.get("doc_preview") or {}
sidebar_open = bool(doc_state.get("open") and (doc_state.get("markdown") or "").strip())
sidebar_fs = bool(sidebar_open and doc_state.get("fullscreen"))

if sidebar_fs:
    st.markdown(
        """
        <style>
        [data-testid="stHorizontalBlock"] > [data-testid="column"]:first-child {
            display: none !important;
        }
        [data-testid="stHorizontalBlock"] > [data-testid="column"]:last-child {
            flex: 1 1 100% !important;
            width: 100% !important;
            max-width: 100% !important;
        }
        @media (max-width: 768px) {
            [data-testid="stHorizontalBlock"] {
                flex-direction: column !important;
            }
            [data-testid="stHorizontalBlock"] > [data-testid="column"] {
                width: 100% !important;
                flex: 1 1 100% !important;
            }
        }
        </style>
        """,
        unsafe_allow_html=True,
    )
    chat_col, doc_col = st.columns([0.01, 0.99], gap="small")
elif sidebar_open:
    st.markdown(
        """
        <style>
        @media (max-width: 768px) {
            [data-testid="stHorizontalBlock"] {
                flex-direction: column-reverse !important;
            }
            [data-testid="stHorizontalBlock"] > [data-testid="column"] {
                width: 100% !important;
                flex: 1 1 100% !important;
            }
        }
        </style>
        """,
        unsafe_allow_html=True,
    )
    chat_col, doc_col = st.columns([0.44, 0.56], gap="large")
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
        _render_document_preview_sidebar()
