from __future__ import annotations

from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import queue
import random
import threading
import time
from typing import Any
import uuid

import streamlit as st

# ----------------------------------------------------------------------
# Kiểm tra & import các module nội bộ an toàn cho môi trường Web
# ----------------------------------------------------------------------
_IMPORT_ERROR: str | None = None

try:
    from modules import brain, personalization, reasoning, storage
    from modules.split_pane import render_splitter_controller
    from modules.word_exporter import (
        WORD_STYLE_PRESETS,
        count_document_stats,
        docx_bytes_to_markdown,
        extract_word_title_and_body,
        markdown_to_docx_bytes,
        markdown_to_preview_html,
        suggest_word_filename,
        wants_word_edit,
        wants_word_file,
    )
except Exception as exc:  # noqa: BLE001
    _IMPORT_ERROR = f"{type(exc).__name__}: {exc}"

try:
    from streamlit.runtime.scriptrunner import add_script_run_ctx, get_script_run_ctx
except Exception:  # noqa: BLE001
    add_script_run_ctx = None  # type: ignore[assignment]
    get_script_run_ctx = None  # type: ignore[assignment]

st.set_page_config(
    page_title="VTUS AI — Trợ lý Suy luận & Soạn thảo Word",
    page_icon=":material/bolt:",
    layout="wide",
)

if _IMPORT_ERROR:
    st.error("Ứng dụng web chưa khởi động được do thiếu module hoặc thư viện phụ thuộc.")
    st.code(_IMPORT_ERROR, language="text")
    st.info(
        "Nếu đang chạy trên Streamlit Cloud, hãy kiểm tra file `requirements.txt` "
        "(ví dụ: `beautifulsoup4`, `python-docx`, `requests`, `pypdf`, `openpyxl`, `pillow`, v.v.) "
        "và bấm **Reboot app** trong phần *Manage app*."
    )
    st.stop()


def _resolve_sessions_dir() -> Path:
    """Ưu tiên thư mục dự án, tự chuyển sang /tmp nếu môi trường web hạn chế ghi."""
    base_dir = Path(__file__).resolve().parent
    candidates = [
        base_dir / "data" / "sessions",
        Path(os.environ.get("TMPDIR", "/tmp")) / "vtus_ai_web" / "sessions",
    ]
    for candidate in candidates:
        try:
            candidate.mkdir(parents=True, exist_ok=True)
            test_file = candidate / ".write_test"
            test_file.write_text("ok", encoding="utf-8")
            test_file.unlink(missing_ok=True)
            return candidate
        except OSError:
            continue
    fallback = Path.cwd() / ".vtus_sessions"
    fallback.mkdir(parents=True, exist_ok=True)
    return fallback


SESSIONS_DIR = _resolve_sessions_dir()
_FILE_LOCK = threading.Lock()

ALLOWED_UPLOAD_TYPES = [
    "pdf", "docx", "doc", "csv", "xlsx", "xls", "txt", "png", "jpg", "jpeg", "webp",
]
HISTORY_LIMIT = 8
TIMER_TICK = 0.08
RENDER_INTERVAL = 0.04
CURSOR = ":primary[▍]"

ALL_SUGGESTIONS = [
    "Soạn file Word báo cáo tổng kết dự án chuyên nghiệp có bảng tiến độ",
    "Phân tích và so sánh ưu nhược điểm các hướng học AI thực chiến năm 2026",
    "Lên kế hoạch học và ôn tập hiệu quả trong 1 tuần (xuất bản Word)",
    "Tra cứu và tóm tắt các điểm mới đáng chú ý về công nghệ AI gần đây",
    "Giải thích khái niệm phức tạp bằng ví dụ thực tế, dễ hiểu",
    "Kiểm tra, tối ưu và tìm bug giúp mình đoạn code hoặc văn bản này",
    "Soạn file Word mẫu đơn đề xuất / công văn hành chính chuẩn thể thức",
    "Lập bảng quản lý chi tiêu cá nhân hằng tháng đơn giản, dễ áp dụng",
    "Soạn email công việc ngắn gọn, lịch sự và thuyết phục",
    "Tạo bộ câu hỏi ôn tập trắc nghiệm kèm đáp án giải thích chi tiết",
    "Sắp xếp lại lịch trình ngày làm việc khoa học, giảm trì hoãn",
    "Tóm tắt ý chính tài liệu đính kèm thành đề cương Word rõ ràng",
]

WORD_QUICK_TEMPLATES: dict[str, tuple[str, str]] = {
    "Báo cáo công việc": (
        "Báo cáo tiến độ công việc",
        "# Báo cáo tiến độ công việc\n\n"
        "**Người lập:** ...  \n"
        "**Ngày báo cáo:** " + f"{datetime.now():%d/%m/%Y}\n\n"
        "## 1. Tóm tắt điều hành\n\n"
        "Trình bày ngắn gọn mục tiêu, kết quả nổi bật và mức độ hoàn thành trong kỳ.\n\n"
        "## 2. Kết quả thực hiện\n\n"
        "| Hạng mục | Tiến độ | Trạng thái | Ghi chú |\n"
        "|---|---|---|---|\n"
        "| Nhiệm vụ 1 | 100% | Hoàn thành | Đạt KPI đề ra |\n"
        "| Nhiệm vụ 2 | 75% | Đang thực hiện | Dự kiến xong cuối tuần |\n\n"
        "## 3. Khó khăn & Đề xuất\n\n"
        "- Khó khăn: ...\n"
        "- Giải pháp đề xuất: ...\n\n"
        "## 4. Kế hoạch kỳ tiếp theo\n\n"
        "1. Hoàn tất hạng mục còn tồn đọng.\n"
        "2. Triển khai giai đoạn tiếp theo.\n",
    ),
    "Kế hoạch dự án": (
        "Kế hoạch triển khai dự án",
        "# Kế hoạch triển khai dự án\n\n"
        "## 1. Mục tiêu dự án\n\n"
        "Nêu rõ mục tiêu tổng quát và các chỉ số đo lường thành công (KPI).\n\n"
        "## 2. Phạm vi & Nhân sự\n\n"
        "- **Phạm vi:** ...\n"
        "- **Nhóm thực hiện:** ...\n\n"
        "## 3. Lộ trình thực hiện\n\n"
        "| Giai đoạn | Thời gian | Đầu ra chính | Phụ trách |\n"
        "|---|---|---|---|\n"
        "| Khởi động | Tuần 1 | Tài liệu yêu cầu | PM |\n"
        "| Phát triển | Tuần 2–3 | Sản phẩm thử nghiệm | Team Kỹ thuật |\n"
        "| Nghiệm thu | Tuần 4 | Bàn giao chính thức | Toàn nhóm |\n\n"
        "## 4. Quản trị rủi ro\n\n"
        "> Luôn dự phòng tối thiểu 15% thời gian cho kiểm thử và hiệu chỉnh.\n",
    ),
    "Công văn / Đơn": (
        "Đơn đề xuất công việc",
        "# CỘNG HÒA XÃ HỘI CHỦ NGHĨA VIỆT NAM\n"
        "**Độc lập - Tự do - Hạnh phúc**\n\n"
        "---\n\n"
        "## ĐƠN ĐỀ XUẤT\n\n"
        "**Kính gửi:** Ban Giám đốc / Trưởng bộ phận ...\n\n"
        "Tôi tên là: **...**  \n"
        "Chức vụ / Đơn vị: **...**\n\n"
        "Nay tôi viết đơn này kính đề nghị Quý cấp xem xét phê duyệt nội dung sau:\n\n"
        "1. **Lý do đề xuất:** ...\n"
        "2. **Nội dung chi tiết:** ...\n"
        "3. **Thời gian dự kiến:** ...\n\n"
        "Rất mong nhận được sự xem xét và hỗ trợ của Quý cấp.\n\n"
        "Xin chân thành cảm ơn!\n\n"
        "*Người làm đơn*\n",
    ),
}


# ----------------------------------------------------------------------
# Tiện ích định dạng & tương thích phiên bản Streamlit
# ----------------------------------------------------------------------
def _stable_digest(text: str) -> str:
    return hashlib.md5(text.encode("utf-8")).hexdigest()[:10]


def _clean_model_label(label: str) -> str:
    cleaned = label.replace("|", " ").replace("·", " ")
    return " ".join(cleaned.split())


def _get_clean_model_options() -> dict[str, str]:
    raw_options = getattr(
        brain,
        "MODEL_OPTIONS",
        {"Auto (Thông minh)": brain.AUTO_MODEL_ID},
    )
    return {_clean_model_label(k): v for k, v in raw_options.items()}


def _pick_suggestions(count: int = 4, exclude: list[str] | None = None) -> list[str]:
    excluded_set = set(exclude or [])
    pool = [item for item in ALL_SUGGESTIONS if item not in excluded_set]
    if len(pool) < count:
        pool = list(ALL_SUGGESTIONS)
    return random.sample(pool, k=min(count, len(pool)))


# ----------------------------------------------------------------------
# Quản lý phiên trò chuyện (An toàn trên Web / Cloud)
# ----------------------------------------------------------------------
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
    with _FILE_LOCK:
        for path in SESSIONS_DIR.glob("*.json"):
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
                if isinstance(data, dict) and data.get("id"):
                    msgs = data.get("messages") if isinstance(data.get("messages"), list) else []
                    for idx, m in enumerate(msgs):
                        if isinstance(m, dict) and not m.get("id"):
                            m["id"] = f"{data['id']}_{idx}"
                    sessions.append({
                        "id": str(data["id"]),
                        "title": str(data.get("title") or "Cuộc trò chuyện mới"),
                        "updated_at": str(data.get("updated_at") or ""),
                        "messages": msgs,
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
    payload = json.dumps(record, ensure_ascii=False, indent=2)
    with _FILE_LOCK:
        try:
            tmp_path = path.with_suffix(f".{os.getpid()}.{threading.get_ident()}.tmp")
            tmp_path.write_text(payload, encoding="utf-8")
            tmp_path.replace(path)
        except OSError:
            try:
                path.write_text(payload, encoding="utf-8")
            except OSError:
                pass


def _delete_session_record(session_id: str) -> None:
    path = _session_file(session_id)
    with _FILE_LOCK:
        try:
            if path.parent.resolve() == SESSIONS_DIR.resolve() and path.exists():
                path.unlink()
        except OSError:
            pass


def _make_session_title(first_user_msg: str) -> str:
    cleaned = " ".join((first_user_msg or "").strip().split())
    if not cleaned:
        return "Cuộc trò chuyện mới"
    return cleaned[:38] + ("..." if len(cleaned) > 38 else "")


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
        or t.startswith("Không gọi được")
        or t.startswith("HTTP 404")
        or t.startswith("HTTP 429")
        or t.startswith("HTTP 503")
        or lower.startswith("xin lỗi, tôi không thể thực hiện yêu cầu")
        or lower.startswith("xin lỗi, tôi không thể cung cấp dự đoán")
        or lower.startswith("xin lỗi, tôi không thể giúp bạn")
    )


# ----------------------------------------------------------------------
# Chuẩn bị prompt & tài liệu + Callback quản lý khung Word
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


def _load_doc_into_word(markdown_body: str, default_title: str = "Tài liệu VTUS AI", open_pane: bool = True) -> None:
    title, body = extract_word_title_and_body(markdown_body, default_title=default_title)
    st.session_state.word_doc_title = title
    st.session_state.word_doc_markdown = body
    st.session_state.word_editor_text = body
    if open_pane:
        st.session_state.word_pane_open = True


def _toggle_word_pane() -> None:
    nxt = not bool(st.session_state.get("word_pane_open", False))
    st.session_state.word_pane_open = nxt
    if not nxt:
        st.session_state.word_fullscreen = False


def _close_word_pane() -> None:
    st.session_state.word_pane_open = False
    st.session_state.word_fullscreen = False


def _toggle_word_fullscreen() -> None:
    if not st.session_state.get("word_pane_open", False):
        st.session_state.word_pane_open = True
    st.session_state.word_fullscreen = not bool(st.session_state.get("word_fullscreen", False))


def _sync_split_pct() -> None:
    state = st.session_state.get("vtus_splitter")
    if isinstance(state, dict) and state.get("left_pct") is not None:
        try:
            val = int(state["left_pct"])
            st.session_state.split_left_pct = max(25, min(75, val))
        except (TypeError, ValueError):
            pass


def _sync_word_editor() -> None:
    edited = st.session_state.get("word_editor_text", "")
    st.session_state.word_doc_markdown = edited
    title, _ = extract_word_title_and_body(
        edited,
        default_title=st.session_state.get("word_doc_title", "Tài liệu VTUS AI"),
    )
    if title:
        st.session_state.word_doc_title = title


# ----------------------------------------------------------------------
# Hiển thị tin nhắn trong khung Chat
# ----------------------------------------------------------------------
def _render_thinking_replay(msg: dict) -> None:
    steps = msg.get("steps") or []
    thought = (msg.get("thought") or "").strip()
    if not steps and not thought:
        return
    elapsed = msg.get("elapsed")
    sec_label = f"{elapsed:.1f}s" if isinstance(elapsed, (int, float)) else "xong"
    with st.status(f"Đã suy luận trong {sec_label}", type="compact", state="complete"):
        for step in steps:
            if not isinstance(step, dict):
                continue
            with st.status(step.get("label") or "Bước xử lý", type="step", state="complete"):
                detail = (step.get("detail") or "").strip()
                if detail:
                    st.markdown(detail)
        if thought:
            with st.status("Quá trình tư duy của mô hình", type="step", state="complete"):
                st.markdown(thought[:4000] + ("\n\n...(đã rút gọn)" if len(thought) > 4000 else ""))


def _render_message_content(msg: dict, msg_key: str = "") -> None:
    if msg.get("role") == "assistant":
        _render_thinking_replay(msg)

    if msg.get("web_note"):
        st.caption(f":material/public: {msg['web_note']}")

    content = msg.get("content") or ""
    if content:
        st.markdown(content)

    if msg.get("role") == "assistant" and content.strip() and not _is_error_message(content):
        uid = msg.get("id") or msg_key or _stable_digest(content)
        with st.container(horizontal=True, vertical_alignment="center"):
            st.button(
                "Xem bản Word" if msg.get("is_word") else "Mở trong Word",
                icon=":material/article:",
                key=f"to_word_{uid}",
                type="primary" if msg.get("is_word") else "tertiary",
                on_click=_load_doc_into_word,
                args=(content, msg.get("word_title") or "Tài liệu VTUS AI", True),
                help="Mở nội dung này ở khung xem trước Word bên phải",
            )
            if msg.get("is_word"):
                doc_title, doc_body = extract_word_title_and_body(content)
                docx_bytes = markdown_to_docx_bytes(
                    doc_body,
                    default_title=doc_title,
                    style_preset=st.session_state.get("word_style_preset", "classic"),
                )
                st.download_button(
                    label="Tải .docx",
                    data=docx_bytes,
                    file_name=suggest_word_filename(doc_title),
                    mime="application/vnd.openxmlformats-officedocument.wordprocessingml.document",
                    icon=":material/download:",
                    key=f"dl_word_{uid}",
                    type="secondary",
                    on_click="ignore",
                )

        meta_bits: list[str] = []
        if msg.get("model_used"):
            meta_bits.append(str(msg["model_used"]))
        total = msg.get("elapsed")
        first = msg.get("first_token")
        if isinstance(total, (int, float)):
            if isinstance(first, (int, float)):
                meta_bits.append(f"Bắt đầu {first:.1f}s · Hoàn tất {total:.1f}s")
            else:
                meta_bits.append(f"Hoàn tất {total:.1f}s")
        if meta_bits:
            st.caption(" · ".join(meta_bits))


# ----------------------------------------------------------------------
# Chạy lượt trả lời ở luồng nền, stream thinking + text theo thời gian thực
# ----------------------------------------------------------------------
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
    doc_context: str = "",
) -> None:
    temperature = float(st.session_state.get("temperature", 0.7))
    reasoning_mode = str(st.session_state.get("reasoning_mode", "balanced"))
    search_mode = str(st.session_state.get("search_mode", "auto"))
    cross_verify = bool(st.session_state.get("cross_verify", False))
    profile = st.session_state.get("user_profile") or personalization.load_profile()
    persona_inst = personalization.build_persona_instruction(profile)

    active_word_md = (st.session_state.get("word_doc_markdown") or "").strip()
    is_word_edit = wants_word_edit(raw_user_query, has_active_doc=bool(active_word_md))
    is_word_request = wants_word_file(raw_user_query) or is_word_edit

    prompt_for_model = effective_prompt
    if is_word_request:
        prompt_for_model += (
            "\n\n[Hệ thống: Ứng dụng có khung xem trước và xuất trực tiếp file Word (.docx) ở bên phải. "
            "Hãy viết thẳng nội dung tài liệu hoàn chỉnh bằng Markdown chuẩn (# tiêu đề chính, ## mục lớn, "
            "bảng Markdown nếu có số liệu, gạch đầu dòng rõ ràng). KHÔNG từ chối và KHÔNG viết code Python tạo file "
            "trừ khi người dùng hỏi cách lập trình.]"
        )

    def _work(q: queue.Queue, stop: threading.Event) -> None:
        for ev in reasoning.run_reasoning_pipeline(
            effective_prompt=prompt_for_model,
            raw_user_query=raw_user_query,
            selected_model=selected_model,
            history_slice=history_slice,
            long_term_memory=long_term_memory,
            persona_instruction=persona_inst,
            doc_context=doc_context,
            media_parts=media_parts or None,
            temperature=temperature,
            reasoning_mode=reasoning_mode,
            search_mode=search_mode,
            cross_verify=cross_verify,
            stop_event=stop,
            is_word_mode=is_word_request,
            active_word_context=active_word_md if is_word_edit else "",
        ):
            if stop.is_set():
                return
            q.put(ev)

    reply = ""
    error_text: str | None = None
    first_token: float | None = None
    text = ""
    thought_text = ""
    worker_error: Exception | None = None
    collected_sources: list[dict[str, str]] = []
    web_note_text = ""
    model_used_label = ""
    completed_steps: list[dict[str, str]] = []

    with st.chat_message("assistant"):
        note_ph = st.empty()
        thinking_status = st.status(":shimmer[VTUS AI đang phân tích...]", type="compact", expanded=True)
        step_widgets: dict[str, Any] = {}
        thought_step = None
        thought_ph = None
        body_ph = st.empty()

        started = time.monotonic()
        q, stop = _start_worker(_work)
        last_draw = 0.0
        last_thought_draw = 0.0

        try:
            while True:
                try:
                    ev = q.get(timeout=TIMER_TICK)
                except queue.Empty:
                    if first_token is None and not text:
                        sec = time.monotonic() - started
                        thinking_status.update(label=f":shimmer[Đang suy luận... {sec:.1f}s]")
                    continue

                kind = ev[0]
                if kind == "step_start":
                    _, step_id, step_label = ev
                    step_widgets[step_id] = thinking_status.status(
                        f":shimmer[{step_label}]", type="step", expanded=True
                    )
                elif kind == "step_done":
                    _, step_id, step_label, step_detail = ev
                    sw = step_widgets.get(step_id)
                    if sw is None:
                        sw = thinking_status.status(step_label, type="step")
                    if step_detail:
                        sw.markdown(step_detail)
                    sw.update(label=step_label, state="complete", expanded=False)
                    completed_steps.append({"label": str(step_label), "detail": str(step_detail or "")})
                elif kind == "note":
                    web_note_text = str(ev[1] or "").strip()
                    if web_note_text:
                        note_ph.caption(f":material/public: {web_note_text}")
                elif kind == "sources":
                    collected_sources = list(ev[1] or [])
                elif kind == "model":
                    model_used_label = str(ev[1] or "")
                elif kind == "thought":
                    thought_text += str(ev[1] or "")
                    if thought_step is None:
                        thought_step = thinking_status.status(
                            ":shimmer[Quá trình tư duy của mô hình]", type="step", expanded=True
                        )
                        thought_ph = thought_step.empty()
                    now = time.monotonic()
                    if thought_ph is not None and now - last_thought_draw >= RENDER_INTERVAL:
                        thought_ph.markdown(thought_text[-3500:] + " ▌")
                        last_thought_draw = now
                elif kind == "chunk":
                    if first_token is None:
                        first_token = time.monotonic() - started
                        if thought_step is not None and thought_ph is not None:
                            thought_ph.markdown(thought_text[:4000])
                            thought_step.update(label="Quá trình tư duy của mô hình", state="complete", expanded=False)
                    text += str(ev[1] or "")
                    now = time.monotonic()
                    if now - last_draw >= RENDER_INTERVAL:
                        body_ph.markdown(text + f" {CURSOR}")
                        last_draw = now
                elif kind == "meta":
                    meta = ev[1] if isinstance(ev[1], dict) else {}
                    if meta.get("model_used"):
                        model_used_label = str(meta["model_used"])
                elif kind == "error":
                    worker_error = ev[1]
                elif kind == "end":
                    break
        finally:
            stop.set()

        elapsed = time.monotonic() - started
        if thought_step is not None and thought_ph is not None:
            thought_ph.markdown(thought_text[:4000] + ("\n\n...(đã rút gọn)" if len(thought_text) > 4000 else ""))
            thought_step.update(label="Quá trình tư duy của mô hình", state="complete", expanded=False)

        if completed_steps or thought_text:
            thinking_status.update(
                label=f"Đã suy luận trong {elapsed:.1f}s",
                state="complete" if worker_error is None else "error",
                expanded=False,
            )
        else:
            thinking_status.update(
                label=f"Hoàn tất trong {elapsed:.1f}s",
                state="complete" if worker_error is None else "error",
                expanded=False,
            )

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
                for src in collected_sources[:5]:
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
        record: dict[str, Any] = {
            "id": uuid.uuid4().hex[:8],
            "role": "assistant",
            "content": reply,
            "elapsed": round(elapsed, 1),
        }
        if first_token is not None:
            record["first_token"] = round(first_token, 1)
        if web_note_text:
            record["web_note"] = web_note_text
        if model_used_label:
            record["model_used"] = model_used_label
        if completed_steps:
            record["steps"] = completed_steps
        if thought_text.strip():
            record["thought"] = thought_text.strip()[:6000]
        if is_word_request:
            doc_title, doc_body = extract_word_title_and_body(reply)
            record["is_word"] = True
            record["word_title"] = doc_title
            _load_doc_into_word(doc_body, default_title=doc_title, open_pane=True)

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
# Khởi tạo Session State tập trung
# ----------------------------------------------------------------------
def _init_session_state() -> None:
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

    if "user_profile" not in st.session_state:
        st.session_state.user_profile = personalization.load_profile()

    st.session_state.setdefault("pending_prompt", None)
    st.session_state.setdefault("visible_suggestions", _pick_suggestions(4))
    st.session_state.setdefault("last_failed_prompt", None)
    st.session_state.setdefault("last_error", None)
    st.session_state.setdefault("flash_notes", [])
    st.session_state.setdefault("session_doc_chunks", {})
    st.session_state.setdefault("session_doc_names", {})

    # Cài đặt AI VTUS
    st.session_state.setdefault("reasoning_mode", "balanced")
    st.session_state.setdefault("search_mode", "auto")
    st.session_state.setdefault("cross_verify", False)
    st.session_state.setdefault("temperature", 0.7)

    # Trạng thái khung Word & thanh kéo chia đôi
    st.session_state.setdefault("word_pane_open", False)
    st.session_state.setdefault("word_fullscreen", False)
    st.session_state.setdefault("split_left_pct", 52)
    st.session_state.setdefault("word_doc_title", "")
    st.session_state.setdefault("word_doc_markdown", "")
    st.session_state.setdefault("word_editor_text", "")
    st.session_state.setdefault("word_style_preset", "classic")
    st.session_state.setdefault("word_include_hf", True)
    st.session_state.setdefault("word_view_mode", "Xem trước A4")


_init_session_state()

current_session = next(
    (s for s in st.session_state.sessions if s["id"] == st.session_state.active_session_id),
    None,
)
if current_session is None:
    current_session = st.session_state.sessions[0]
    st.session_state.active_session_id = current_session["id"]


# ----------------------------------------------------------------------
# Sidebar: Mô hình, Suy luận, Tìm kiếm, Cá nhân hóa, Lịch sử phiên
# ----------------------------------------------------------------------
with st.sidebar:
    with st.container(horizontal=True, vertical_alignment="center", horizontal_alignment="distribute"):
        st.title("VTUS AI", anchor=False)
        with st.popover("", icon=":material/sensors:", help="Trạng thái API Keys & Tìm kiếm"):
            st.markdown("**Trạng thái nhà cung cấp**")
            for item in brain.get_provider_status():
                if item["configured"]:
                    if item["cooldown_s"] > 0:
                        st.caption(f"⏳ **{item['name']}** — chờ {item['cooldown_s']}s ({item['models']})")
                    else:
                        st.caption(f":green-badge[Sẵn sàng] **{item['name']}** · {item['models']}")
                else:
                    st.caption(f":gray-badge[Chưa cấu hình] **{item['name']}**")

    model_options = _get_clean_model_options()
    if "model_label" not in st.session_state or st.session_state.model_label not in model_options:
        st.session_state.model_label = next(iter(model_options.keys()))

    selected_label = st.selectbox(
        "Mô hình AI",
        options=list(model_options.keys()),
        key="model_label",
    )
    selected_model = model_options[selected_label]

    has_key_fn = getattr(brain, "model_has_key", None)
    if callable(has_key_fn) and not has_key_fn(selected_model):
        st.warning("Chưa có API key cho nhà cung cấp này. VTUS AI sẽ tự chuyển sang model dự phòng.")

    reasoning_labels = {k: v["label"] for k, v in reasoning.REASONING_MODES.items()}
    reasoning_keys = list(reasoning_labels.keys())
    cur_r = st.session_state.get("reasoning_mode", "balanced")
    if cur_r not in reasoning_keys:
        cur_r = "balanced"
    picked_r = st.segmented_control(
        "Chế độ suy luận",
        options=reasoning_keys,
        format_func=lambda k: reasoning_labels[k],
        default=cur_r,
        key="reasoning_mode_ctrl",
    )
    if picked_r:
        st.session_state.reasoning_mode = picked_r
    st.caption(reasoning.REASONING_MODES[st.session_state.reasoning_mode]["desc"])

    if st.session_state.reasoning_mode == "deep":
        st.toggle(
            "Tự kiểm chứng chéo (2 model)",
            key="cross_verify",
            help="Model thứ 2 từ nhà cung cấp khác sẽ rà soát logic và hoàn thiện câu trả lời.",
        )

    search_keys = list(reasoning.SEARCH_MODES.keys())
    cur_s = st.session_state.get("search_mode", "auto")
    if cur_s not in search_keys:
        cur_s = "auto"
    picked_s = st.segmented_control(
        "Tìm kiếm Internet",
        options=search_keys,
        format_func=lambda k: reasoning.SEARCH_MODES[k],
        default=cur_s,
        key="search_mode_ctrl",
    )
    if picked_s:
        st.session_state.search_mode = picked_s

    with st.expander("Cá nhân hóa & Trí nhớ", icon=":material/psychology:", expanded=False):
        prof = dict(st.session_state.user_profile)
        p_name = st.text_input("Tên của bạn", value=prof.get("user_name", ""), key="prof_name")
        persona_keys = list(personalization.PERSONA_PRESETS.keys())
        cur_persona = prof.get("persona", "personal")
        if cur_persona not in persona_keys:
            cur_persona = "personal"
        p_persona = st.selectbox(
            "Vai trò trợ lý",
            options=persona_keys,
            index=persona_keys.index(cur_persona),
            format_func=lambda k: personalization.PERSONA_PRESETS[k]["label"],
            key="prof_persona",
        )
        p_style = st.text_input(
            "Phong cách trả lời",
            value=prof.get("response_style", ""),
            placeholder="Ví dụ: Ngắn gọn, có ví dụ thực tế...",
            key="prof_style",
        )
        p_custom = st.text_area(
            "Chỉ dẫn riêng",
            value=prof.get("custom_instruction", ""),
            height=68,
            placeholder="Quy tắc ưu tiên riêng cho VTUS AI...",
            key="prof_custom",
        )
        memory_input = st.text_area(
            "Trí nhớ dài hạn",
            value=st.session_state.long_term_memory,
            height=90,
            placeholder="Nhập thông tin hoặc sở thích muốn AI nhớ lâu dài...",
            key="mem_input_box",
        )
        if st.button("Lưu hồ sơ & trí nhớ", icon=":material/save:", width="stretch", type="primary"):
            saved_prof = personalization.save_profile({
                "user_name": p_name,
                "persona": p_persona,
                "response_style": p_style,
                "custom_instruction": p_custom,
            })
            st.session_state.user_profile = saved_prof
            st.session_state.long_term_memory = memory_input.strip()
            if hasattr(storage, "save_memory"):
                storage.save_memory(st.session_state.long_term_memory)
            st.toast("Đã lưu cá nhân hóa và trí nhớ dài hạn!", icon=":material/check_circle:")

    with st.expander("Cài đặt nâng cao", icon=":material/tune:", expanded=False):
        st.slider(
            "Độ sáng tạo (Temperature)",
            min_value=0.0,
            max_value=1.2,
            step=0.1,
            key="temperature",
        )

    st.space("small")
    if st.button("Cuộc trò chuyện mới", icon=":material/edit_square:", width="stretch", type="primary"):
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
    with st.container(gap=None):
        for sess in list(st.session_state.sessions):
            sess_id = sess["id"]
            is_active = sess_id == current_session["id"]
            btn_label = f"{sess['title']} ({len(sess['messages'])})"

            col_open, col_del = st.columns([0.84, 0.16], gap="xxsmall")
            with col_open:
                if st.button(
                    f"**{btn_label}**" if is_active else btn_label,
                    key=f"open_sess_{sess_id}",
                    type="primary" if is_active else "tertiary",
                    width="stretch",
                    wrap=False,
                ):
                    if not is_active:
                        st.session_state.active_session_id = sess_id
                        st.session_state.last_failed_prompt = None
                        st.session_state.last_error = None
                        st.rerun()
            with col_del:
                if st.button(
                    "",
                    icon=":material/delete:",
                    key=f"del_sess_{sess_id}",
                    type="tertiary",
                    help="Xóa phiên này",
                ):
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
# Các hàm dựng khu vực Chat (trái) và khung Xem trước Word (phải)
# ----------------------------------------------------------------------
def _render_chat_input_widget() -> Any:
    placeholder = (
        "Hỏi VTUS AI, đính kèm tài liệu/ảnh, hoặc yêu cầu tạo/sửa file Word..."
    )
    try:
        return st.chat_input(
            placeholder,
            accept_file="multiple",
            file_type=ALLOWED_UPLOAD_TYPES,
            submit_mode="stop",
            key="vtus_chat_input",
        )
    except TypeError:
        try:
            return st.chat_input(
                placeholder,
                accept_file="multiple",
                file_type=ALLOWED_UPLOAD_TYPES,
                key="vtus_chat_input",
            )
        except TypeError:
            return st.chat_input("Nhập câu hỏi cho VTUS AI...", key="vtus_chat_input")


def _process_chat_submission(raw_chat_input: Any) -> bool:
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

    if not user_prompt and not attached_docs:
        return False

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

    user_msg_record: dict[str, Any] = {
        "id": uuid.uuid4().hex[:8],
        "role": "user",
        "content": display_text,
    }
    current_session["messages"].append(user_msg_record)
    current_session["updated_at"] = datetime.now().isoformat(timespec="seconds")
    _save_session_record(current_session)

    with st.chat_message("user"):
        _render_message_content(user_msg_record)

    if attached_docs:
        with st.spinner("Đang đọc tài liệu/hình ảnh..."):
            effective_prompt, file_status, media_parts = _prepare_prompt(base_query, attached_docs)
        doc_names, new_chunks = personalization.chunk_document_blocks(effective_prompt)
        if new_chunks:
            sess_chunks = st.session_state.session_doc_chunks.setdefault(current_session["id"], [])
            sess_chunks.extend(new_chunks)
            st.session_state.session_doc_chunks[current_session["id"]] = sess_chunks[-120:]
            sess_names = st.session_state.session_doc_names.setdefault(current_session["id"], [])
            for dn in doc_names:
                if dn not in sess_names:
                    sess_names.append(dn)
    else:
        effective_prompt, file_status, media_parts = _prepare_prompt(base_query, None)

    if file_status:
        st.session_state.flash_notes.append(f":material/attach_file: {file_status}")

    retrieved_doc_ctx = ""
    if not attached_docs:
        existing_chunks = st.session_state.session_doc_chunks.get(current_session["id"]) or []
        if existing_chunks:
            retrieved_doc_ctx = personalization.retrieve_relevant_doc_chunks(
                existing_chunks, query=base_query, top_k=5, max_chars=7000
            )

    _run_assistant_turn(
        session=current_session,
        effective_prompt=effective_prompt,
        raw_user_query=base_query,
        selected_model=selected_model,
        long_term_memory=st.session_state.long_term_memory,
        history_slice=_history_before_last_user(current_session["messages"]),
        media_parts=media_parts,
        doc_context=retrieved_doc_ctx,
    )
    return True


def _render_chat_body() -> None:
    sess_doc_names = st.session_state.session_doc_names.get(current_session["id"]) or []
    if sess_doc_names:
        st.caption(f":material/description: Tài liệu đang nhớ trong phiên: {', '.join(sess_doc_names)}")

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
        if st.button("Thử lại lượt cuối", icon=":material/refresh:", key=f"retry_{current_session['id']}"):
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
        st.space("small")
        with st.container(horizontal=True, horizontal_alignment="distribute", vertical_alignment="center"):
            st.markdown("**Gợi ý bắt đầu nhanh**")
            if st.button("Đổi gợi ý", icon=":material/shuffle:", key="refresh_suggestions", type="tertiary"):
                st.session_state.visible_suggestions = _pick_suggestions(
                    4, exclude=st.session_state.visible_suggestions
                )
                st.rerun()

        cols = st.columns(2, gap="small")
        for idx, suggestion in enumerate(st.session_state.visible_suggestions):
            with cols[idx % 2]:
                if st.button(
                    suggestion,
                    key=f"quick_{idx}_{_stable_digest(suggestion)}",
                    width="stretch",
                    wrap=True,
                ):
                    st.session_state.pending_prompt = suggestion
                    st.rerun()


def _render_word_preview_panel(*, fullscreen: bool = False) -> None:
    is_fs = bool(fullscreen)
    doc_md = (st.session_state.get("word_doc_markdown") or "").strip()
    doc_title = (st.session_state.get("word_doc_title") or "").strip() or "Tài liệu VTUS AI"

    with st.container(border=True):
        with st.container(horizontal=True, horizontal_alignment="distribute", vertical_alignment="center"):
            st.subheader("Xem trước tài liệu Word", icon=":material/description:", anchor=False)
            with st.container(horizontal=True, vertical_alignment="center", gap="xsmall"):
                st.button(
                    "Thu gọn" if is_fs else "Toàn màn hình",
                    icon=":material/fullscreen_exit:" if is_fs else ":material/fullscreen:",
                    key="word_btn_fullscreen",
                    type="secondary",
                    on_click=_toggle_word_fullscreen,
                    help="Chuyển chế độ toàn màn hình cho khung Word",
                )
                st.button(
                    "",
                    icon=":material/close:",
                    key="word_btn_close",
                    type="tertiary",
                    on_click=_close_word_pane,
                    help="Đóng khung Word",
                )

        if not doc_md:
            st.info(
                "Chưa có tài liệu Word nào được mở. Hãy yêu cầu VTUS AI tạo file Word ở khung Chat, "
                "chọn nút **Mở trong Word** dưới bất kỳ câu trả lời nào, hoặc dùng mẫu nhanh bên dưới.",
                icon=":material/info:",
            )

            with st.container(horizontal=True, vertical_alignment="center"):
                for tpl_label, (tpl_title, tpl_body) in WORD_QUICK_TEMPLATES.items():
                    st.button(
                        tpl_label,
                        icon=":material/post_add:",
                        key=f"tpl_{_stable_digest(tpl_label)}",
                        on_click=_load_doc_into_word,
                        args=(tpl_body, tpl_title, True),
                    )

                latest_assistant = next(
                    (
                        m for m in reversed(current_session["messages"])
                        if m.get("role") == "assistant"
                        and (m.get("content") or "").strip()
                        and not _is_error_message(m.get("content") or "")
                    ),
                    None,
                )
                if latest_assistant is not None:
                    st.button(
                        "Lấy câu trả lời gần nhất",
                        icon=":material/input:",
                        key="pull_last_reply_word",
                        type="primary",
                        on_click=_load_doc_into_word,
                        args=(latest_assistant["content"], "Tài liệu VTUS AI", True),
                    )

            uploaded_docx = st.file_uploader(
                "Hoặc tải lên file .docx để xem trước và chỉnh sửa",
                type=["docx"],
                key="upload_docx_preview",
            )
            if uploaded_docx is not None:
                try:
                    converted_md = docx_bytes_to_markdown(bytes(uploaded_docx.getvalue()))
                    if converted_md:
                        _load_doc_into_word(
                            converted_md,
                            default_title=Path(uploaded_docx.name).stem,
                            open_pane=True,
                        )
                        st.rerun()
                except Exception as exc:
                    st.error(f"Không đọc được file Word: {exc}")
            return

        ctrl_cols = st.columns([0.44, 0.34, 0.22], vertical_alignment="bottom", gap="small")
        with ctrl_cols[0]:
            new_title = st.text_input(
                "Tiêu đề tài liệu",
                value=doc_title,
                key="word_title_input",
                placeholder="Nhập tiêu đề tài liệu...",
            )
            if new_title.strip() and new_title.strip() != doc_title:
                st.session_state.word_doc_title = new_title.strip()
                doc_title = new_title.strip()

        with ctrl_cols[1]:
            preset_keys = list(WORD_STYLE_PRESETS.keys())
            cur_preset = st.session_state.get("word_style_preset", "classic")
            if cur_preset not in preset_keys:
                cur_preset = "classic"
            st.selectbox(
                "Mẫu trình bày",
                options=preset_keys,
                index=preset_keys.index(cur_preset),
                format_func=lambda k: WORD_STYLE_PRESETS[k]["label"],
                key="word_style_preset",
            )

        with ctrl_cols[2]:
            docx_bytes = markdown_to_docx_bytes(
                doc_md,
                default_title=doc_title,
                style_preset=st.session_state.get("word_style_preset", "classic"),
                include_header_footer=bool(st.session_state.get("word_include_hf", True)),
            )
            st.download_button(
                "Tải .docx",
                data=docx_bytes,
                file_name=suggest_word_filename(doc_title),
                mime="application/vnd.openxmlformats-officedocument.wordprocessingml.document",
                icon=":material/download:",
                type="primary",
                width="stretch",
                key="word_panel_download",
                on_click="ignore",
            )

        view_options = (
            ["Xem trước A4", "Chỉnh sửa", "Song song"]
            if is_fs
            else ["Xem trước A4", "Chỉnh sửa"]
        )
        cur_view = st.session_state.get("word_view_mode", "Xem trước A4")
        if cur_view not in view_options:
            cur_view = "Xem trước A4"

        with st.container(horizontal=True, horizontal_alignment="distribute", vertical_alignment="center"):
            picked_view = st.segmented_control(
                "Chế độ xem Word",
                options=view_options,
                default=cur_view,
                label_visibility="collapsed",
                key="word_view_mode_ctrl",
            )
            if picked_view:
                st.session_state.word_view_mode = picked_view
            st.checkbox("Header & số trang", key="word_include_hf")

        stats = count_document_stats(doc_md)
        st.caption(
            f":material/article: `{suggest_word_filename(doc_title)}` · "
            f"{stats['words']} từ · {stats['headings']} đề mục · ~{stats['est_pages']} trang A4"
        )

        active_view = st.session_state.word_view_mode
        preview_height = 640 if is_fs else 500
        preview_html = markdown_to_preview_html(
            doc_md,
            title=doc_title,
            style_preset=st.session_state.get("word_style_preset", "classic"),
            include_header_footer=bool(st.session_state.get("word_include_hf", True)),
        )

        if active_view in ("Chỉnh sửa", "Song song"):
            if st.session_state.get("word_editor_text") != doc_md:
                st.session_state.word_editor_text = doc_md

        if active_view == "Song song" and is_fs:
            ed_col, pv_col = st.columns([0.46, 0.54], gap="medium")
            with ed_col:
                st.text_area(
                    "Nội dung Markdown",
                    height=preview_height,
                    key="word_editor_text",
                    on_change=_sync_word_editor,
                )
            with pv_col:
                st.iframe(
                    preview_html,
                    height=preview_height,
                    alt=f"Bản xem trước trang A4 của tài liệu {doc_title}",
                )
        elif active_view == "Chỉnh sửa":
            st.text_area(
                "Chỉnh sửa nội dung tài liệu (Markdown)",
                height=preview_height,
                key="word_editor_text",
                on_change=_sync_word_editor,
            )
        else:
            st.iframe(
                preview_html,
                height=preview_height,
                alt=f"Bản xem trước trang A4 của tài liệu {doc_title}",
            )


# ----------------------------------------------------------------------
# Thanh tiêu đề Workspace & Bố cục 2 khung (Kéo giãn / Đóng-Mở / Toàn màn hình)
# ----------------------------------------------------------------------
word_open = bool(st.session_state.get("word_pane_open", False))
word_fullscreen = bool(st.session_state.get("word_fullscreen", False)) and word_open
has_word_doc = bool((st.session_state.get("word_doc_markdown") or "").strip())

with st.container(horizontal=True, horizontal_alignment="distribute", vertical_alignment="center"):
    with st.container(horizontal=True, vertical_alignment="center", gap="small"):
        st.header(
            current_session["title"] if current_session["messages"] else "VTUS AI",
            anchor=False,
        )
        mode_badge = reasoning.REASONING_MODES[st.session_state.reasoning_mode]["label"]
        st.badge(mode_badge, icon=":material/neurology:", color="violet")
        if st.session_state.search_mode != "off":
            st.badge(
                f"Web: {reasoning.SEARCH_MODES[st.session_state.search_mode]}",
                icon=":material/public:",
                color="blue",
            )

    with st.container(horizontal=True, vertical_alignment="center", gap="xsmall"):
        word_toggle_label = "Đóng khung Word" if word_open else (
            "Mở khung Word (có tài liệu)" if has_word_doc else "Mở khung Word"
        )
        st.button(
            word_toggle_label,
            icon=":material/right_panel_close:" if word_open else ":material/article:",
            key="top_toggle_word",
            type="secondary" if word_open else ("primary" if has_word_doc else "secondary"),
            on_click=_toggle_word_pane,
        )
        if word_open:
            st.button(
                "Thu gọn toàn màn hình" if word_fullscreen else "Word toàn màn hình",
                icon=":material/fullscreen_exit:" if word_fullscreen else ":material/fullscreen:",
                key="top_toggle_fullscreen",
                type="secondary",
                on_click=_toggle_word_fullscreen,
            )

submitted = False

if word_fullscreen:
    _render_word_preview_panel(fullscreen=True)
elif word_open:
    with st.container(key="vtus_split_root"):
        left_pct = max(25, min(75, int(st.session_state.get("split_left_pct", 52))))
        with st.container(key="vtus_split_cols"):
            chat_col, word_col = st.columns(
                [left_pct, 100 - left_pct],
                gap="small",
                wrap=False,
            )

        with chat_col:
            chat_box = st.container(height=560, border=True)
            raw_chat_input = _render_chat_input_widget()
            with chat_box:
                _render_chat_body()
                submitted = _process_chat_submission(raw_chat_input)

        with word_col:
            _render_word_preview_panel(fullscreen=False)

        render_splitter_controller(
            left_pct=left_pct,
            min_pct=25,
            max_pct=75,
            key="vtus_splitter",
            on_left_pct_change=_sync_split_pct,
        )
else:
    chat_main_slot = st.container()
    raw_chat_input = _render_chat_input_widget()
    with chat_main_slot:
        _render_chat_body()
        submitted = _process_chat_submission(raw_chat_input)

if submitted:
    st.rerun()
