from __future__ import annotations

from datetime import datetime
import json
from pathlib import Path
import queue
import random
import re
import threading
import time
from typing import Any
import uuid

import pandas as pd
import streamlit as st

from modules import (
    adaptive_engine,
    brain,
    config,
    doc_generator,
    image_generator,
    knowledge_engine,
    learning_engine,
    memory_engine,
    model_router,
    orchestrator,
    output_formatter,
    personalization,
    reasoning,
    shared_store,
    social_search,
    storage,
    ui_theme,
    unified_context,
    web_search,
)
from modules.security import redact_secrets
from modules.split_pane import render_splitter_controller
from modules.word_editor_v2 import render_editable_a4_sheet
from modules.word_exporter import (
    WORD_FONT_OPTIONS,
    WORD_FONT_SIZES,
    WORD_STYLE_PRESETS,
    count_document_stats,
    docx_bytes_to_markdown,
    extract_word_title_and_body,
    markdown_to_body_html,
    markdown_to_docx_bytes,
    markdown_to_preview_html,
    suggest_word_filename,
    wants_word_edit,
    wants_word_file,
)

try:
    from streamlit.runtime.scriptrunner import add_script_run_ctx, get_script_run_ctx
except Exception:  # noqa: BLE001
    add_script_run_ctx = None  # type: ignore[assignment]
    get_script_run_ctx = None  # type: ignore[assignment]

st.set_page_config(
    page_title="VTUS AI — Trung tâm Điều phối Đa Mô Hình & Word",
    page_icon=":material/bolt:",
    layout="wide",
)

def _get_active_theme_type() -> str:
    try:
        ctx_theme = getattr(st, "context", None)
        t_obj = getattr(ctx_theme, "theme", None) if ctx_theme is not None else None
        t_val = getattr(t_obj, "type", None) if t_obj is not None else None
        if isinstance(t_val, str) and t_val.lower() in ("light", "dark"):
            return t_val.lower()
    except Exception:
        pass
    return "dark"


st.html(
    ui_theme.build_futuristic_css(
        effects_enabled=bool(st.session_state.get("ui_effects_enabled", True)),
        reduced_motion=bool(st.session_state.get("ui_reduced_motion", False)),
    )
)
st.html(
    ui_theme.render_dynamic_wallpaper_html(
        enabled=bool(st.session_state.get("ui_wallpaper_enabled", True)),
        preset=str(st.session_state.get("ui_wallpaper_preset", "all")),
        theme_type=_get_active_theme_type(),
        interval_s=int(st.session_state.get("ui_wallpaper_interval", 14)),
        overlay_opacity=float(st.session_state.get("ui_wallpaper_opacity", 0.56)),
        reduced_motion=bool(st.session_state.get("ui_reduced_motion", False)),
        start_offset=int(st.session_state.get("ui_wallpaper_offset", 0)),
    )
)

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
SESSIONS_DIR = DATA_DIR / "sessions"
SESSIONS_DIR.mkdir(parents=True, exist_ok=True)

ALLOWED_UPLOAD_TYPES = list(config.ALLOWED_UPLOAD_TYPES)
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
def _clean_model_label(label: str) -> str:
    cleaned = label.replace("|", " ").replace("·", " ")
    return " ".join(cleaned.split())


def _get_clean_model_options() -> dict[str, str]:
    getter = getattr(brain, "get_model_options", None)
    raw_options = (
        getter()
        if callable(getter)
        else getattr(
            brain,
            "MODEL_OPTIONS",
            {"Auto (Thông minh)": brain.AUTO_MODEL_ID},
        )
    )
    return {_clean_model_label(k): v for k, v in raw_options.items()}


def _pick_suggestions(count: int = 4, exclude: list[str] | None = None) -> list[str]:
    excluded_set = set(exclude or [])
    pool = [item for item in ALL_SUGGESTIONS if item not in excluded_set]
    if len(pool) < count:
        pool = list(ALL_SUGGESTIONS)
    return random.sample(pool, k=min(count, len(pool)))


_GREEK_TO_LATEX = {
    "α": r"\alpha",
    "β": r"\beta",
    "γ": r"\gamma",
    "δ": r"\delta",
    "ε": r"\varepsilon",
    "ζ": r"\zeta",
    "η": r"\eta",
    "θ": r"\theta",
    "λ": r"\lambda",
    "μ": r"\mu",
    "ν": r"\nu",
    "π": r"\pi",
    "ρ": r"\rho",
    "σ": r"\sigma",
    "τ": r"\tau",
    "φ": r"\varphi",
    "χ": r"\chi",
    "ψ": r"\psi",
    "ω": r"\omega",
}

_HTML_SUB_MATH_RE = re.compile(
    r"(?<![A-Za-zÀ-ỹ0-9_])([α-ωΑ-ΩA-Za-z])\s*<sub>\s*([A-Za-z0-9+\-_=,]+)\s*</sub>"
)
_HTML_SUP_MATH_RE = re.compile(
    r"(?<![A-Za-zÀ-ỹ0-9_])([α-ωΑ-ΩA-Za-z0-9)])\s*<sup>\s*([A-Za-z0-9+\-_=,]+)\s*</sup>"
)
_FENCED_CODE_SPLIT_RE = re.compile(r"(```[\s\S]*?```)")


def _replace_html_sub(match: re.Match[str]) -> str:
    base = match.group(1)
    sub = match.group(2).strip()
    latex_base = _GREEK_TO_LATEX.get(base, base)
    return f"${latex_base}_{{{sub}}}$"


def _replace_html_sup(match: re.Match[str]) -> str:
    base = match.group(1)
    sup = match.group(2).strip()
    latex_base = _GREEK_TO_LATEX.get(base, base)
    return f"${latex_base}^{{{sup}}}$"


def _fix_latex_prose(segment: str) -> str:
    segment = _HTML_SUB_MATH_RE.sub(_replace_html_sub, segment)
    segment = _HTML_SUP_MATH_RE.sub(_replace_html_sup, segment)
    segment = re.sub(r"\\\[\s*(.*?)\s*\\\]", r"\n$$\n\1\n$$\n", segment, flags=re.DOTALL)
    segment = re.sub(r"\\\(\s*(.*?)\s*\\\)", r"$\1$", segment, flags=re.DOTALL)
    segment = re.sub(r"(?m)^\s*undefined\s*$", "", segment)
    return segment


def _fix_latex_format(text: str, *, streaming: bool = False) -> str:
    """Chuẩn hóa Markdown thuần (loại bỏ <br> ngoài code block), LaTeX và bảng biểu."""
    return output_formatter.normalize_markdown_output(text, streaming=streaming)


# ----------------------------------------------------------------------
# Quản lý phiên trò chuyện (SQLite Shared Store + JSON tương thích)
# ----------------------------------------------------------------------
def _current_user_key() -> str:
    return storage._sanitize_user_key(st.session_state.get("active_user_key", "default"))


def _create_new_session_record(title: str = "Cuộc trò chuyện mới") -> dict:
    return shared_store.create_session(title=title, user_key=_current_user_key())


def _load_all_sessions() -> list[dict]:
    return shared_store.list_sessions(user_key=_current_user_key())


def _ensure_startup_empty_session(sessions: list[dict]) -> tuple[list[dict], str]:
    for s in sessions:
        if not s.get("messages"):
            return sessions, s["id"]
    new_sess = _create_new_session_record()
    sessions.insert(0, new_sess)
    return sessions, new_sess["id"]


def _save_session_record(record: dict) -> None:
    saved = shared_store.save_session(record, user_key=_current_user_key())
    record["messages"] = saved["messages"]


def _delete_session_record(session_id: str) -> None:
    shared_store.delete_session(session_id, user_key=_current_user_key())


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
    with st.status(f"Đã suy luận trong {sec_label}", type="compact", state="complete", expanded=False):
        for step in steps:
            if not isinstance(step, dict):
                continue
            with st.status(step.get("label") or "Bước xử lý", type="step", state="complete", expanded=False):
                detail = (step.get("detail") or "").strip()
                if detail:
                    st.markdown(_fix_latex_format(detail))
        if thought:
            with st.status("Quá trình tư duy của mô hình", type="step", state="complete", expanded=False):
                st.markdown(_fix_latex_format(thought[:4000]) + ("\n\n...(đã rút gọn)" if len(thought) > 4000 else ""))


def _handle_message_feedback(fb_key: str, msg: dict, user_key: str, session_id: str) -> None:
    raw_val = st.session_state.get(fb_key)
    if raw_val not in (0, 1):
        return
    rating = 1 if raw_val == 1 else -1
    msg["feedback"] = rating
    learning_engine.record_feedback(
        message_id=str(msg.get("id") or fb_key),
        rating=rating,
        user_key=user_key,
        session_id=session_id,
        reply_preview=str(msg.get("content") or "")[:240],
        model_used=str(msg.get("model_used") or ""),
        task_type=str(msg.get("task_type") or ""),
        reasoning_mode=str(st.session_state.get("reasoning_mode") or ""),
        search_used=bool(msg.get("search_used", False)),
        self_eval_score=int(msg.get("self_eval_score", 100) or 100),
    )


def _render_message_content(msg: dict, msg_key: str = "") -> None:
    if msg.get("role") == "assistant":
        _render_thinking_replay(msg)

    if msg.get("web_note"):
        st.caption(f":material/public: {msg['web_note']}")

    content = msg.get("content") or ""
    if content:
        st.markdown(_fix_latex_format(content))

    gen_imgs = msg.get("generated_images") or []
    if isinstance(gen_imgs, list) and gen_imgs:
        uid_img = msg.get("id") or msg_key or str(abs(hash(content)))
        for idx_img, img_meta in enumerate(gen_imgs):
            if not isinstance(img_meta, dict):
                continue
            img_bytes = image_generator.load_generated_image_bytes(img_meta)
            img_fn = str(img_meta.get("filename") or f"vtus_ai_{uid_img}_{idx_img}.png")
            cap = (
                f"{img_meta.get('model_used') or 'Cloudflare'} · "
                f"{img_meta.get('width') or '?'}×{img_meta.get('height') or '?'} px"
            )
            if img_bytes:
                alt_desc = str(img_meta.get("original_prompt") or "Hình ảnh tạo bởi VTUS AI")[:140]
                st.image(img_bytes, caption=cap, width="content", alt=alt_desc)
                st.download_button(
                    label=f"Tải ảnh PNG ({img_fn})",
                    data=img_bytes,
                    file_name=img_fn,
                    mime="image/png",
                    icon=":material/download:",
                    key=f"dl_img_{uid_img}_{idx_img}",
                    type="primary",
                    on_click="ignore",
                )
            else:
                st.caption(f":material/image_not_supported: Ảnh đã tạo `{img_fn}` (không còn file cục bộ trên máy chủ).")

    if msg.get("role") == "assistant" and content.strip() and not _is_error_message(content):
        uid = msg.get("id") or msg_key or str(abs(hash(content)))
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
            if msg.get("export_pdf"):
                pdf_title = msg.get("word_title") or "Tài liệu VTUS AI"
                pdf_bytes = doc_generator.create_pdf_bytes(content, title=pdf_title)
                st.download_button(
                    label="Tải .pdf",
                    data=pdf_bytes,
                    file_name=suggest_word_filename(pdf_title).replace(".docx", ".pdf"),
                    mime="application/pdf",
                    icon=":material/picture_as_pdf:",
                    key=f"dl_pdf_{uid}",
                    type="secondary",
                    on_click="ignore",
                )
            fb_key = f"fb_{uid}"
            if fb_key not in st.session_state and msg.get("feedback") in (1, -1):
                st.session_state[fb_key] = 1 if msg.get("feedback") == 1 else 0
            st.feedback(
                "thumbs",
                key=fb_key,
                persist_state="session",
                on_change=_handle_message_feedback,
                args=(fb_key, msg, _current_user_key(), str(st.session_state.get("active_session_id") or "")),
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
    user_key = _current_user_key()
    profile = st.session_state.get("user_profile") or personalization.load_profile(user_key=user_key)
    persona_inst = personalization.build_persona_instruction(profile)

    active_word_md = (st.session_state.get("word_doc_markdown") or "").strip()
    is_word_edit = wants_word_edit(raw_user_query, has_active_doc=bool(active_word_md))
    is_word_request = wants_word_file(raw_user_query) or is_word_edit
    wants_pdf_export = bool(re.search(r"\b(?:xuất|tạo|làm)\s+(?:file\s+)?pdf\b", raw_user_query, re.IGNORECASE))
    session_id = str(session.get("id") or "")
    session_title = str(session.get("title") or "")
    active_word_title = str(st.session_state.get("word_doc_title") or "")

    prompt_for_model = effective_prompt + (
        "\n\n[Hệ thống: Dùng Markdown thuần để xuống dòng. TUYỆT ĐỐI KHÔNG tự chèn thẻ HTML <br>, <br/>, <br />, "
        "<sub> hoặc <sup> (trong bảng Markdown hãy dùng dấu `; ` hoặc ` / `). "
        "Khi viết công thức toán luôn đặt hoàn chỉnh trong $...$ hoặc $$...$$, "
        "và tránh nhét cụm tiếng Việt có dấu vào bên trong \\text{...}.]"
    )
    if is_word_request:
        prompt_for_model += (
            "\n\n[Hệ thống: Ứng dụng có khung xem trước và xuất trực tiếp file Word (.docx) ở bên phải. "
            "Hãy viết thẳng nội dung tài liệu hoàn chỉnh bằng Markdown chuẩn (# tiêu đề chính, ## mục lớn, "
            "bảng Markdown nếu có số liệu, gạch đầu dòng rõ ràng). KHÔNG từ chối và KHÔNG viết code Python tạo file "
            "trừ khi người dùng hỏi cách lập trình.]"
        )

    council_models_selected: list[str] | None = None
    if reasoning_mode == "council":
        cm1 = str(st.session_state.get("council_model_1") or "").strip()
        cm2 = str(st.session_state.get("council_model_2") or "").strip()
        if cm1 and cm2:
            council_models_selected = [cm1, cm2]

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
            session_id=session_id,
            user_key=user_key,
            active_word_title=active_word_title,
            session_title=session_title,
            council_models=council_models_selected,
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
    turn_meta: dict[str, Any] = {}
    generated_images_meta: list[dict[str, Any]] = []
    generated_images_bytes: dict[str, bytes] = {}

    ui_mascot = str(st.session_state.get("ui_mascot", "iron_core"))
    ui_fx = bool(st.session_state.get("ui_effects_enabled", True))
    ui_rm = bool(st.session_state.get("ui_reduced_motion", False))
    assistant_avatar = _get_vtus_chat_avatar()

    with st.chat_message("assistant", avatar=assistant_avatar):
        led_ph = st.empty()
        led_ph.html(
            ui_theme.render_led_status_html(
                "thinking",
                "VTUS AI đang phân tích...",
                mascot_id=ui_mascot,
                effects_enabled=ui_fx,
                reduced_motion=ui_rm,
            )
        )
        note_ph = st.empty()
        thinking_status = st.status(":shimmer[VTUS AI đang phân tích...]", type="compact", expanded=False)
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
                    led_state = "searching" if step_id == "search" else ("processing" if step_id in ("docs", "image", "council", "social", "synth", "verify") else "thinking")
                    led_ph.html(
                        ui_theme.render_led_status_html(
                            led_state,
                            str(step_label),
                            mascot_id=ui_mascot,
                            effects_enabled=ui_fx,
                            reduced_motion=ui_rm,
                        )
                    )
                    step_widgets[step_id] = thinking_status.status(
                        f":shimmer[{step_label}]", type="step", expanded=False
                    )
                elif kind == "step_done":
                    _, step_id, step_label, step_detail = ev
                    sw = step_widgets.get(step_id)
                    if sw is None:
                        sw = thinking_status.status(step_label, type="step", expanded=False)
                    if step_detail:
                        sw.markdown(_fix_latex_format(step_detail))
                    sw.update(label=step_label, state="complete", expanded=False)
                    completed_steps.append({"label": str(step_label), "detail": str(step_detail or "")})
                elif kind == "note":
                    web_note_text = str(ev[1] or "").strip()
                    if web_note_text:
                        note_ph.caption(f":material/public: {web_note_text}")
                elif kind == "sources":
                    collected_sources = list(ev[1] or [])
                elif kind == "image_result":
                    img_payload = ev[1] if isinstance(ev[1], dict) else {}
                    img_meta = img_payload.get("meta") if isinstance(img_payload.get("meta"), dict) else None
                    if img_meta:
                        generated_images_meta.append(img_meta)
                        raw_b = img_payload.get("image_bytes")
                        if isinstance(raw_b, (bytes, bytearray)) and img_meta.get("image_id"):
                            generated_images_bytes[str(img_meta["image_id"])] = bytes(raw_b)
                elif kind == "model":
                    model_used_label = str(ev[1] or "")
                elif kind == "thought":
                    thought_text += str(ev[1] or "")
                    if thought_step is None:
                        thought_step = thinking_status.status(
                            ":shimmer[Quá trình tư duy của mô hình]", type="step", expanded=False
                        )
                        thought_ph = thought_step.empty()
                    now = time.monotonic()
                    if thought_ph is not None and now - last_thought_draw >= RENDER_INTERVAL:
                        thought_ph.markdown(_fix_latex_format(thought_text[-3500:]) + " ▌")
                        last_thought_draw = now
                elif kind == "chunk":
                    if first_token is None:
                        first_token = time.monotonic() - started
                        if thought_step is not None and thought_ph is not None:
                            thought_ph.markdown(_fix_latex_format(thought_text[:4000]))
                            thought_step.update(label="Quá trình tư duy của mô hình", state="complete", expanded=False)
                    text += str(ev[1] or "")
                    now = time.monotonic()
                    if now - last_draw >= RENDER_INTERVAL:
                        body_ph.markdown(_fix_latex_format(text, streaming=True) + f" {CURSOR}")
                        last_draw = now
                elif kind == "meta":
                    meta = ev[1] if isinstance(ev[1], dict) else {}
                    turn_meta.update(meta)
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
            thought_ph.markdown(_fix_latex_format(thought_text[:4000]) + ("\n\n...(đã rút gọn)" if len(thought_text) > 4000 else ""))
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
        led_ph.html(
            ui_theme.render_led_status_html(
                "error" if worker_error is not None else "done",
                f"Cảnh báo lỗi ({elapsed:.1f}s)" if worker_error is not None else f"Hoàn tất trong {elapsed:.1f}s",
                mascot_id=ui_mascot,
                effects_enabled=ui_fx,
                reduced_motion=ui_rm,
            )
        )

        text = text.strip()
        if not text and worker_error is not None:
            safe_err = redact_secrets(str(worker_error), config.all_configured_secrets())
            error_text = f"Đã xảy ra lỗi khi gọi mô hình: {safe_err}"
            body_ph.markdown(error_text)
        elif not text:
            error_text = "Mô hình chưa trả về nội dung."
            body_ph.markdown(error_text)
        else:
            if (
                collected_sources
                and not brain.user_forbids_links(raw_user_query)
                and "**Nguồn tham khảo:**" not in text
            ):
                links_md = []
                for src in collected_sources[:6]:
                    s_title = (src.get("title") or "").strip()
                    s_url = (src.get("url") or "").strip()
                    if s_title and s_url:
                        c_tag = str(src.get("content_type") or "web").upper()
                        p_lbl = str(src.get("display_published_at") or "không rõ ngày phát hành")
                        u_lbl = f" · cập nhật: {src['updated_at']}" if src.get("updated_at") else ""
                        r_lbl = f" · thu thập: {src['retrieved_at']}" if src.get("retrieved_at") else ""
                        links_md.append(f"- `[{c_tag}]` [{s_title}]({s_url}) — *{p_lbl}{u_lbl}{r_lbl}*")
                if links_md:
                    text += "\n\n---\n**Nguồn tham khảo:**\n" + "\n".join(links_md)
            reply = text
            body_ph.markdown(_fix_latex_format(reply))
            for idx_g, gm in enumerate(generated_images_meta):
                gid = str(gm.get("image_id") or idx_g)
                gb = generated_images_bytes.get(gid) or image_generator.load_generated_image_bytes(gm)
                if gb:
                    alt_desc = str(gm.get("original_prompt") or "Hình ảnh tạo bởi VTUS AI")[:140]
                    st.image(gb, caption=f"{gm.get('model_used') or 'Cloudflare'}", width="content", alt=alt_desc)
                    st.download_button(
                        label="Tải ảnh PNG",
                        data=gb,
                        file_name=str(gm.get("filename") or f"vtus_ai_{gid}.png"),
                        mime="image/png",
                        icon=":material/download:",
                        key=f"dl_live_img_{gid}_{idx_g}",
                        type="primary",
                        on_click="ignore",
                    )
            if worker_error is not None:
                safe_err = redact_secrets(str(worker_error), config.all_configured_secrets())
                note = f"Phản hồi bị ngắt giữa chừng: {safe_err}"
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
        if turn_meta.get("task_type"):
            record["task_type"] = str(turn_meta["task_type"])
        if "search_used" in turn_meta:
            record["search_used"] = bool(turn_meta["search_used"])
        if isinstance(turn_meta.get("self_eval_score"), int):
            record["self_eval_score"] = turn_meta["self_eval_score"]
        if completed_steps:
            record["steps"] = completed_steps
        if thought_text.strip():
            record["thought"] = thought_text.strip()[:6000]
        if generated_images_meta:
            record["generated_images"] = generated_images_meta
        if is_word_request:
            doc_title, doc_body = extract_word_title_and_body(reply)
            record["is_word"] = True
            record["word_title"] = doc_title
            _load_doc_into_word(doc_body, default_title=doc_title, open_pane=True)
        if wants_pdf_export:
            doc_title, _ = extract_word_title_and_body(reply)
            record["export_pdf"] = True
            record["word_title"] = doc_title

        session["messages"].append(record)
        session["updated_at"] = datetime.now().isoformat(timespec="seconds")
        _save_session_record(session)
        unified_context.capture_turn_memory(
            raw_user_query,
            user_key=user_key,
            session_id=session_id,
        )
        st.session_state.last_error = None
        st.session_state.last_failed_prompt = None
        st.session_state.last_failed_raw_query = None
    else:
        session["updated_at"] = datetime.now().isoformat(timespec="seconds")
        _save_session_record(session)
        st.session_state.last_failed_prompt = effective_prompt
        st.session_state.last_failed_raw_query = raw_user_query
        st.session_state.last_error = error_text or reply or "Không nhận được phản hồi."


# ----------------------------------------------------------------------
# Khởi tạo Session State tập trung
# ----------------------------------------------------------------------
def _init_session_state() -> None:
    st.session_state.setdefault("active_user_key", "default")
    u_key = _current_user_key()

    if (
        not isinstance(st.session_state.get("sessions"), list)
        or "active_session_id" not in st.session_state
    ):
        loaded_sessions = _load_all_sessions()
        st.session_state.sessions, st.session_state.active_session_id = _ensure_startup_empty_session(
            loaded_sessions
        )

    if "long_term_memory" not in st.session_state:
        mem = storage.load_memory(user_key=u_key) if hasattr(storage, "load_memory") else ""
        st.session_state.long_term_memory = str(mem or "").strip()

    if not st.session_state.get("_mem_legacy_synced", False):
        memory_engine.sync_legacy_long_term_memory(user_key=u_key)
        st.session_state._mem_legacy_synced = True

    if "user_profile" not in st.session_state:
        st.session_state.user_profile = personalization.load_profile(user_key=u_key)

    st.session_state.setdefault("pending_prompt", None)
    st.session_state.setdefault("visible_suggestions", _pick_suggestions(4))
    st.session_state.setdefault("last_failed_prompt", None)
    st.session_state.setdefault("last_failed_raw_query", None)
    st.session_state.setdefault("last_error", None)
    st.session_state.setdefault("flash_notes", [])
    st.session_state.setdefault("session_doc_chunks", {})
    st.session_state.setdefault("session_doc_names", {})
    st.session_state.setdefault("working_memory_notes", "")
    st.session_state.setdefault("pending_mem_conflict", None)

    # Cài đặt AI VTUS & Giao diện Futuristic (luôn nạp từ file đã lưu theo người dùng)
    saved_ui = personalization.load_ui_settings(user_key=u_key)
    for _k, _v in saved_ui.items():
        st.session_state.setdefault(_k, _v)
    st.session_state.setdefault("cross_verify", False)
    st.session_state.setdefault("ui_wallpaper_offset", 0)
    # Chuẩn hóa nếu phiên cũ từng lưu 'deep' hoặc 'always'
    if st.session_state.get("reasoning_mode") not in reasoning.REASONING_MODES:
        st.session_state.reasoning_mode = "balanced"
    if st.session_state.get("search_mode") not in reasoning.SEARCH_MODES:
        st.session_state.search_mode = "auto"

    # Trạng thái khung Word & thanh kéo chia đôi
    st.session_state.setdefault("word_pane_open", False)
    st.session_state.setdefault("word_fullscreen", False)
    st.session_state.setdefault("split_left_pct", 52)
    st.session_state.setdefault("word_doc_title", "")
    st.session_state.setdefault("word_doc_markdown", "")
    st.session_state.setdefault("word_editor_text", "")
    st.session_state.setdefault("word_style_preset", "classic")
    st.session_state.setdefault("word_font_family", "Times New Roman")
    st.session_state.setdefault("word_font_size", 13)
    st.session_state.setdefault("word_include_hf", True)
    st.session_state.setdefault("word_view_mode", "Xem trước A4")
    st.session_state.setdefault("word_a4_rev", 0)


def _persist_ui_settings() -> None:
    u_key = _current_user_key()
    personalization.save_ui_settings(
        {
            "show_command_hero": bool(st.session_state.get("show_command_hero", True)),
            "ui_mascot": str(st.session_state.get("ui_mascot", "iron_core")),
            "ui_effects_enabled": bool(st.session_state.get("ui_effects_enabled", True)),
            "ui_reduced_motion": bool(st.session_state.get("ui_reduced_motion", False)),
            "ui_wallpaper_enabled": bool(st.session_state.get("ui_wallpaper_enabled", True)),
            "ui_wallpaper_preset": str(st.session_state.get("ui_wallpaper_preset", "all")),
            "ui_wallpaper_interval": int(st.session_state.get("ui_wallpaper_interval", 14)),
            "ui_wallpaper_opacity": float(st.session_state.get("ui_wallpaper_opacity", 0.56)),
            "reasoning_mode": str(st.session_state.get("reasoning_mode", "balanced")),
            "search_mode": str(st.session_state.get("search_mode", "auto")),
            "temperature": float(st.session_state.get("temperature", 0.7)),
            "council_model_1": str(st.session_state.get("council_model_1", "")),
            "council_model_2": str(st.session_state.get("council_model_2", "")),
        },
        user_key=u_key,
    )


def _auto_save_profile_and_memory() -> None:
    u_key = _current_user_key()
    cur_prof = dict(st.session_state.get("user_profile") or {})
    new_name = str(st.session_state.get("prof_name", cur_prof.get("user_name", ""))).strip()
    new_persona = str(st.session_state.get("prof_persona", cur_prof.get("persona", "personal"))).strip()
    saved_prof = personalization.save_profile(
        {
            "user_name": new_name,
            "persona": new_persona,
            "response_style": cur_prof.get("response_style", "Cân bằng, rõ ràng"),
            "custom_instruction": cur_prof.get("custom_instruction", ""),
        },
        user_key=u_key,
    )
    st.session_state.user_profile = saved_prof
    if "mem_input_box" in st.session_state:
        mem_txt = str(st.session_state.get("mem_input_box") or "").strip()
        st.session_state.long_term_memory = mem_txt
        if hasattr(storage, "save_memory"):
            storage.save_memory(mem_txt, user_key=u_key)


def _get_vtus_chat_avatar() -> Any:
    """Trả về avatar VTUS AI dạng PNG bytes tự đổi màu theo theme sáng/tối & nhân vật đang chọn."""
    mascot_id = str(st.session_state.get("ui_mascot", "iron_core"))
    theme_type = _get_active_theme_type()
    raw = ui_theme.get_chat_avatar_png_bytes(mascot_id=mascot_id, theme_type=theme_type)
    return raw if raw else ":material/smart_toy:"


@st.dialog("Trí nhớ AI & Kho kiến thức", width="large", icon=":material/psychology:")
def _open_memory_knowledge_dialog() -> None:
    u_key = _current_user_key()
    tab_mem, tab_proj, tab_interest, tab_rag, tab_hist = st.tabs(
        ["Trí nhớ 5 tầng", "Dự án & Mục tiêu", "Sở thích & Đề xuất", "Kho kiến thức (RAG)", "Tìm hội thoại cũ"]
    )

    with tab_mem:
        tier_filter = st.segmented_control(
            "Lọc theo tầng trí nhớ",
            options=["all", "long_term", "short_term", "knowledge"],
            format_func=lambda t: {
                "all": "Tất cả",
                "long_term": "Dài hạn",
                "short_term": "Ngắn hạn (TTL)",
                "knowledge": "Kiến thức",
            }.get(t, t),
            default="all",
            key="mem_dlg_tier_filter",
        )
        mems = memory_engine.list_memories(
            user_key=u_key,
            tier=None if tier_filter in (None, "all") else tier_filter,
        )
        if mems:
            df_mem = pd.DataFrame(
                [
                    {
                        "ID": m["id"],
                        "Tầng": m["tier"],
                        "Nhóm": m["slot"] or "-",
                        "Nội dung": m["content"],
                        "Độ quan trọng": m["importance"],
                    }
                    for m in mems
                ]
            )
            st.dataframe(
                df_mem,
                hide_index=True,
                height=250,
                alt="Danh sách trí nhớ đa tầng đang lưu cho người dùng",
            )
        else:
            st.info("Chưa có mục trí nhớ có cấu trúc nào trong tầng này.")

        with st.form("add_structured_mem_form", border=True):
            st.markdown("**Thêm trí nhớ mới (tự kiểm tra mâu thuẫn & lọc thông tin nhạy cảm)**")
            mc1, mc2, mc3 = st.columns([0.55, 0.25, 0.2], gap="small")
            with mc1:
                new_mem_txt = st.text_input(
                    "Nội dung cần ghi nhớ",
                    placeholder="Ví dụ: Tôi là kỹ sư Python, ưu tiên câu trả lời ngắn gọn có code...",
                    key="new_mem_content_in",
                )
            with mc2:
                new_mem_tier = st.selectbox(
                    "Tầng trí nhớ",
                    options=["long_term", "short_term", "knowledge"],
                    format_func=lambda t: {"long_term": "Dài hạn", "short_term": "Ngắn hạn (24h)", "knowledge": "Kiến thức"}[t],
                    key="new_mem_tier_in",
                )
            with mc3:
                new_mem_imp = st.slider("Ưu tiên", min_value=0.3, max_value=1.0, value=0.8, step=0.1, key="new_mem_imp_in")

            if st.form_submit_button("Lưu trí nhớ", type="primary", icon=":material/save:"):
                res = memory_engine.upsert_memory(
                    content=new_mem_txt,
                    tier=new_mem_tier,
                    user_key=u_key,
                    importance=new_mem_imp,
                    resolve_conflicts="ask",
                )
                if res.get("ok"):
                    st.session_state.pending_mem_conflict = None
                    st.success("Đã lưu trí nhớ mới.")
                    st.rerun(scope="fragment")
                elif res.get("status") == "conflict":
                    st.session_state.pending_mem_conflict = {
                        "content": new_mem_txt,
                        "tier": new_mem_tier,
                        "importance": new_mem_imp,
                        "conflicts": res.get("conflicts") or [],
                    }
                else:
                    st.warning(res.get("error") or "Không thể lưu trí nhớ.")

        conflict_state = st.session_state.get("pending_mem_conflict")
        if isinstance(conflict_state, dict) and conflict_state.get("conflicts"):
            st.warning(
                "Phát hiện thông tin mâu thuẫn với mục trí nhớ cũ: "
                + "; ".join(f"\"{c['content']}\" ({c['reason']})" for c in conflict_state["conflicts"][:3])
            )
            with st.container(horizontal=True):
                if st.button("Thay thế mục cũ", type="primary", key="mem_conflict_replace"):
                    memory_engine.upsert_memory(
                        content=conflict_state["content"],
                        tier=conflict_state["tier"],
                        user_key=u_key,
                        importance=conflict_state["importance"],
                        resolve_conflicts="replace",
                    )
                    st.session_state.pending_mem_conflict = None
                    st.rerun(scope="fragment")
                if st.button("Giữ cả hai", key="mem_conflict_keep"):
                    memory_engine.upsert_memory(
                        content=conflict_state["content"],
                        tier=conflict_state["tier"],
                        user_key=u_key,
                        importance=conflict_state["importance"],
                        resolve_conflicts="keep_both",
                    )
                    st.session_state.pending_mem_conflict = None
                    st.rerun(scope="fragment")

        if mems:
            with st.container(horizontal=True, vertical_alignment="bottom"):
                target_mem_id = st.selectbox(
                    "Chọn mục trí nhớ để sửa/xóa",
                    options=[m["id"] for m in mems],
                    format_func=lambda mid: next(
                        (f"[{m['tier']}] {m['content'][:55]}" for m in mems if m["id"] == mid),
                        mid,
                    ),
                    key="mem_edit_select_id",
                )
                cur_mem_obj = next((m for m in mems if m["id"] == target_mem_id), None)
                edited_mem_txt = st.text_input(
                    "Nội dung sửa",
                    value=cur_mem_obj["content"] if cur_mem_obj else "",
                    key="mem_edit_text_val",
                )
                if st.button("Cập nhật", icon=":material/edit:", key="mem_update_btn"):
                    if memory_engine.update_memory(target_mem_id, edited_mem_txt, user_key=u_key):
                        st.rerun(scope="fragment")
                if st.button("Xóa", icon=":material/delete:", key="mem_delete_btn"):
                    if memory_engine.delete_memory(target_mem_id, user_key=u_key):
                        st.rerun(scope="fragment")

    with tab_proj:
        projs = memory_engine.list_projects(user_key=u_key)
        if projs:
            df_proj = pd.DataFrame(
                [
                    {
                        "ID": p["id"],
                        "Tên dự án": p["name"],
                        "Trạng thái": p["status"],
                        "Tiến độ (%)": p["progress_pct"],
                        "Mục tiêu": p["goal"],
                        "Ghi chú": p["notes"],
                    }
                    for p in projs
                ]
            )
            st.dataframe(df_proj, hide_index=True, height=250, alt="Danh sách dự án và tiến độ công việc")
        else:
            st.info("Chưa có dự án nào được lưu trong Project Memory.")

        with st.form("proj_upsert_form", border=True):
            pc1, pc2 = st.columns(2, gap="small")
            with pc1:
                p_title = st.text_input("Tên dự án", placeholder="Ví dụ: Nâng cấp VTUS AI", key="proj_name_in")
                p_goal = st.text_input("Mục tiêu chính", placeholder="Ví dụ: Hoàn thiện RAG và Agent", key="proj_goal_in")
            with pc2:
                p_stat = st.selectbox("Trạng thái", options=["active", "paused", "done"], key="proj_stat_in")
                p_pct = st.slider("Tiến độ (%)", min_value=0, max_value=100, value=30, key="proj_pct_in")
            p_notes = st.text_input("Ghi chú / mốc tiếp theo", key="proj_notes_in")
            if st.form_submit_button("Lưu dự án", type="primary", icon=":material/add_task:"):
                if not p_title.strip():
                    st.error("Vui lòng nhập tên dự án.")
                else:
                    memory_engine.upsert_project(
                        name=p_title,
                        goal=p_goal,
                        status=p_stat,
                        progress_pct=p_pct,
                        notes=p_notes,
                        user_key=u_key,
                    )
                    st.rerun(scope="fragment")

        if projs:
            with st.container(horizontal=True, vertical_alignment="bottom"):
                del_pid = st.selectbox(
                    "Chọn dự án cần xóa",
                    options=[p["id"] for p in projs],
                    format_func=lambda pid: next((p["name"] for p in projs if p["id"] == pid), pid),
                    key="proj_del_select",
                )
                if st.button("Xóa dự án", icon=":material/delete:", key="proj_del_btn"):
                    memory_engine.delete_project(del_pid, user_key=u_key)
                    st.rerun(scope="fragment")

    with tab_interest:
        st.markdown("**Chủ đề quan tâm đang theo dõi (Interest Intelligence)**")
        st.caption(
            "Dữ liệu chỉ dùng cho riêng tài khoản của bạn để ưu tiên gợi ý & nghiên cứu khi bạn yêu cầu. "
            "Không tự gửi thông báo nền và không bó buộc khi bạn hỏi chủ đề mới."
        )
        preset_names = list(adaptive_engine.PRESET_TOPICS.keys())
        cur_interests = adaptive_engine.list_interests(user_key=u_key)
        cur_names = {i["topic"] for i in cur_interests}
        picked_presets = st.pills(
            "Thêm nhanh chủ đề phổ biến",
            options=preset_names,
            selection_mode="multi",
            default=[n for n in preset_names if n in cur_names],
            key="interest_preset_pills",
        )
        with st.container(horizontal=True, vertical_alignment="bottom"):
            custom_topic = st.text_input(
                "Chủ đề tùy chỉnh",
                placeholder="Ví dụ: AI Agents, bán dẫn, bóng đá châu Âu...",
                key="interest_custom_input",
            )
            if st.button("Lưu chủ đề", type="primary", icon=":material/add:", key="interest_save_btn"):
                added_cnt = 0
                for tp in list(picked_presets or []):
                    if tp not in cur_names:
                        r = adaptive_engine.add_interest(tp, user_key=u_key)
                        if r.get("ok"):
                            added_cnt += 1
                if custom_topic.strip():
                    r = adaptive_engine.add_interest(custom_topic.strip(), user_key=u_key)
                    if r.get("ok"):
                        added_cnt += 1
                    else:
                        st.warning(r.get("error") or "Không thể thêm chủ đề.")
                if added_cnt:
                    st.success(f"Đã thêm {added_cnt} chủ đề theo dõi.")
                    st.rerun(scope="fragment")

        cur_interests = adaptive_engine.list_interests(user_key=u_key)
        if cur_interests:
            for item in cur_interests:
                iid = item["id"]
                with st.container(border=True):
                    with st.container(horizontal=True, horizontal_alignment="distribute", vertical_alignment="center"):
                        st.markdown(f"**{item['topic']}**")
                        new_en = st.toggle(
                            "Theo dõi",
                            value=bool(item["enabled"]),
                            key=f"int_tgl_{iid}",
                        )
                        if new_en != bool(item["enabled"]):
                            adaptive_engine.set_interest_enabled(iid, new_en, user_key=u_key)
                            st.rerun(scope="fragment")
                        if st.button("", icon=":material/delete:", key=f"int_del_{iid}", help="Xóa chủ đề"):
                            adaptive_engine.delete_interest(iid, user_key=u_key)
                            st.rerun(scope="fragment")
                    kws = ", ".join(item.get("keywords") or [])
                    if kws:
                        st.caption(f"Từ khóa: {kws}")

            enabled_topics = [i["topic"] for i in cur_interests if i["enabled"]]
            if enabled_topics and st.button(
                "Cập nhật tin theo sở thích ngay",
                icon=":material/travel_explore:",
                key="interest_fetch_now_btn",
            ):
                focus_topic = enabled_topics[0]
                with st.spinner(f"Đang tìm dữ liệu thực tế cho: {focus_topic}..."):
                    w_res = web_search.search_web(f"tin tức mới nhất về {focus_topic}", max_results=3)
                    s_res = social_search.search_social(
                        focus_topic,
                        platforms=("reddit", "hackernews"),
                        max_per_platform=2,
                        user_interests=enabled_topics,
                        user_key=u_key,
                    )
                    combined = list(w_res.get("results") or []) + list(s_res.get("results") or [])
                    st.session_state["last_interest_sources"] = combined[:6]
                    if not combined:
                        st.info("Hiện chưa tìm thấy dữ liệu công khai mới cho chủ đề này.")
        else:
            st.info("Chưa có chủ đề nào được theo dõi. Chọn chủ đề phía trên để bắt đầu.")

        st.divider()
        st.markdown("**Đề xuất thông minh (chỉ dựa trên dữ liệu thực tế)**")
        recs = adaptive_engine.build_recommendations(
            user_key=u_key,
            recent_sources=st.session_state.get("last_interest_sources") or [],
            kb_docs=knowledge_engine.list_documents(user_key=u_key),
        )
        if recs:
            for r_idx, rec in enumerate(recs[:8]):
                with st.container(border=True):
                    st.caption(f":blue-badge[{rec['kind']}] {rec['detail']}")
                    if rec.get("url"):
                        st.markdown(f"[{rec['title']}]({rec['url']})")
                    else:
                        st.markdown(f"**{rec['title']}**")
                        if rec.get("query_hint"):
                            st.caption(f"Gợi ý hỏi: `{rec['query_hint']}`")
        else:
            st.info("Hãy thêm chủ đề quan tâm, dự án hoặc tài liệu để nhận đề xuất phù hợp.")

        st.divider()
        st.markdown("**Phong cách thích nghi đã ghi nhận**")
        ap_rows = adaptive_engine.list_adaptive_preferences(user_key=u_key)
        if ap_rows:
            st.dataframe(
                pd.DataFrame(
                    [
                        {
                            "Thuộc tính": r["pref_key"],
                            "Giá trị": r["pref_value"],
                            "Trước đó": r["previous_value"] or "-",
                            "Nguồn": r["source"],
                        }
                        for r in ap_rows
                    ]
                ),
                hide_index=True,
                alt="Bảng tùy chọn phong cách thích nghi của người dùng",
            )
        else:
            st.caption("Chưa có tùy chọn thích nghi nào được ghi nhận tự động.")

        confirm_reset = st.checkbox(
            "Tôi xác nhận muốn xóa toàn bộ chủ đề quan tâm và tùy chọn thích nghi của tài khoản này",
            key="confirm_reset_adaptive_cb",
        )
        if st.button(
            "Xóa toàn bộ dữ liệu cá nhân hóa",
            icon=":material/delete_forever:",
            disabled=not confirm_reset,
            key="reset_adaptive_btn",
        ):
            r_rst = adaptive_engine.reset_user_adaptive_data(user_key=u_key, confirmed=confirm_reset)
            if r_rst.get("ok"):
                st.session_state["last_interest_sources"] = []
                st.success(
                    f"Đã xóa {r_rst['deleted_interests']} chủ đề và {r_rst['deleted_preferences']} tùy chọn."
                )
                st.rerun(scope="fragment")

    with tab_rag:
        rag_upload = st.file_uploader(
            "Nạp tài liệu vào Kho kiến thức bền vững (PDF, DOCX, PPTX, XLSX, CSV, TXT)",
            type=["pdf", "docx", "pptx", "xlsx", "csv", "txt"],
            accept_multiple_files=True,
            key="rag_kb_uploader",
        )
        if rag_upload and st.button("Lập chỉ mục tài liệu đã chọn", type="primary", icon=":material/upload_file:", key="rag_ingest_btn"):
            for uf in rag_upload:
                ires = knowledge_engine.ingest_uploaded_file(uf, user_key=u_key)
                if ires.get("ok"):
                    st.success(f"Đã nạp `{ires['filename']}` ({ires['chunk_count']} đoạn · {ires['embed_model']}).")
                else:
                    st.error(ires.get("error") or f"Lỗi nạp {getattr(uf, 'name', 'file')}")

        docs = knowledge_engine.list_documents(user_key=u_key)
        if docs:
            df_docs = pd.DataFrame(
                [
                    {
                        "ID": d["doc_id"],
                        "Tên tài liệu": d["filename"],
                        "Định dạng": d["ext"],
                        "Số ký tự": d["char_count"],
                        "Số đoạn (Chunks)": d["chunk_count"],
                    }
                    for d in docs
                ]
            )
            st.dataframe(df_docs, hide_index=True, height=250, alt="Danh sách tài liệu đã lập chỉ mục trong Knowledge Base")

            with st.container(horizontal=True, vertical_alignment="bottom"):
                rag_q = st.text_input("Thử truy vấn RAG", placeholder="Nhập câu hỏi kiểm tra tìm kiếm tài liệu...", key="rag_test_q")
                if st.button("Tìm kiếm", icon=":material/search:", key="rag_test_btn") and rag_q.strip():
                    qres = knowledge_engine.query_knowledge(rag_q, user_key=u_key, top_k=4)
                    if qres.get("hits"):
                        for h in qres["hits"]:
                            st.caption(f"**{h['filename']}** · {h['location']} (score {h['score']})")
                            st.markdown(h["text"][:450] + ("..." if len(h["text"]) > 450 else ""))
                    else:
                        st.info("Không tìm thấy đoạn phù hợp.")

            with st.container(horizontal=True, vertical_alignment="bottom"):
                del_did = st.selectbox(
                    "Chọn tài liệu cần xóa khỏi kho",
                    options=[d["doc_id"] for d in docs],
                    format_func=lambda did: next((d["filename"] for d in docs if d["doc_id"] == did), did),
                    key="rag_del_select",
                )
                if st.button("Xóa tài liệu", icon=":material/delete:", key="rag_del_btn"):
                    knowledge_engine.delete_document(del_did, user_key=u_key)
                    st.rerun(scope="fragment")
        else:
            st.info("Kho kiến thức đang trống. Hãy tải lên tài liệu ở trên hoặc đính kèm trực tiếp trong khung chat.")

    with tab_hist:
        hist_q = st.text_input(
            "Tìm kiếm nội dung hội thoại cũ",
            type="search",
            placeholder="Nhập từ khóa hoặc chủ đề từng trao đổi...",
            key="hist_search_input",
        )
        if hist_q.strip():
            hits = memory_engine.search_chat_history(
                hist_q.strip(), user_key=u_key, sessions_dir=SESSIONS_DIR, max_results=8
            )
            if not hits:
                st.info("Không tìm thấy đoạn hội thoại cũ nào phù hợp.")
            else:
                for idx, h in enumerate(hits):
                    with st.container(border=True):
                        with st.container(horizontal=True, horizontal_alignment="distribute", vertical_alignment="center"):
                            st.markdown(f"**{h['session_title']}** · `{h['role']}` · score {h['score']}")
                            if st.button("Mở phiên này", key=f"jump_hist_{h['session_id']}_{idx}", type="primary"):
                                st.session_state.active_session_id = h["session_id"]
                                st.rerun()
                        st.caption(h["snippet"])


@st.dialog("Quản lý Model & Hiệu năng", width="large", icon=":material/hub:")
def _open_model_manager_dialog() -> None:
    with brain._STATE_LOCK:
        cd_snapshot = dict(brain._COOLDOWN)

    tab_models, tab_providers, tab_add, tab_agents, tab_logs, tab_learn = st.tabs(
        ["Model hoạt động", "Nhà cung cấp", "Thêm Model", "Agent & Tác vụ", "Nhật ký", "Học tập & Sao lưu"]
    )

    with tab_models:
        rows = model_router.get_model_metrics(key_checkers=brain._KEYS, cooldowns=cd_snapshot)
        df_rows = pd.DataFrame(
            [
                {
                    "Tên hiển thị": r["label"],
                    "Nhà cung cấp": r["provider"].upper(),
                    "Phân loại": r["tier"],
                    "Bật": "Có" if r["enabled"] else "Tắt",
                    "API Key": "Sẵn sàng" if r["configured"] else "Thiếu key",
                    "Cooldown (s)": r["cooldown_s"],
                    "Lượt gọi": r["requests"],
                    "Thành công (%)": r["success_rate"],
                    "Ổn định (%)": r["stability"],
                    "Độ trễ TB (ms)": r["avg_latency_ms"],
                    "Tổng token": r["total_tokens"],
                }
                for r in rows
            ]
        )
        st.dataframe(
            df_rows,
            hide_index=True,
            height=250,
            alt="Bảng theo dõi các model AI, độ ổn định, độ trễ và token tiêu thụ",
        )

        with st.container(horizontal=True, vertical_alignment="bottom"):
            toggle_target = st.selectbox(
                "Chọn model để bật/tắt",
                options=[r["id"] for r in rows],
                format_func=lambda mid: next(
                    (f"{r['label']} ({'Đang bật' if r['enabled'] else 'Đang tắt'})" for r in rows if r["id"] == mid),
                    mid,
                ),
                key="mgr_toggle_model_id",
            )
            cur_spec = next((r for r in rows if r["id"] == toggle_target), None)
            if cur_spec is not None:
                if st.button(
                    "Tắt model" if cur_spec["enabled"] else "Bật model",
                    icon=":material/power_settings_new:",
                    key="mgr_toggle_btn",
                ):
                    model_router.set_model_enabled(toggle_target, not cur_spec["enabled"])
                    st.rerun(scope="fragment")
                if cur_spec.get("is_custom") and st.button(
                    "Xóa model tùy chỉnh",
                    icon=":material/delete:",
                    key="mgr_del_custom_btn",
                ):
                    model_router.remove_custom_model(toggle_target)
                    st.rerun(scope="fragment")
            if st.button("Đặt lại thống kê", icon=":material/restart_alt:", key="mgr_reset_stats_btn"):
                model_router.reset_metrics()
                st.rerun(scope="fragment")

    with tab_providers:
        q_rows = model_router.get_provider_quota_summary(
            key_checkers=brain._KEYS, cooldowns=cd_snapshot
        )
        df_prov = pd.DataFrame(
            [
                {
                    "Nhà cung cấp": q["provider"].upper(),
                    "Trạng thái": "Đã cấu hình" if q["configured"] else "Chưa cấu hình",
                    "Số model bật": q["active_models"],
                    "Tổng lượt gọi": q["requests"],
                    "Lỗi 429 (Quota)": q["rate_limits_429"],
                    "Tổng token": q["total_tokens"],
                    "Cooldown tối đa (s)": q["max_cooldown_s"],
                    "Ghi chú giới hạn": q["limit_note"],
                }
                for q in q_rows
            ]
        )
        st.dataframe(
            df_prov,
            hide_index=True,
            height=250,
            alt="Bảng tổng hợp trạng thái và giới hạn sử dụng của 4 nhà cung cấp AI",
        )
        st.caption(
            "Lưu ý: Các gói miễn phí của Gemini, Groq, NVIDIA NIM và OpenRouter đều có giới hạn RPM/RPD/TPM từ nhà cung cấp. "
            "Khi một model gặp lỗi 429 hoặc timeout, Model Router sẽ tự động chuyển sang model khả dụng khác."
        )

    with tab_add:
        with st.form("add_custom_model_form", border=False):
            c1, c2 = st.columns(2, gap="small")
            with c1:
                new_prov = st.selectbox(
                    "Nhà cung cấp",
                    options=list(model_router.VALID_PROVIDERS),
                    format_func=lambda p: p.upper(),
                    key="add_mod_prov",
                )
                new_model_id = st.text_input(
                    "Mã model từ nhà cung cấp",
                    placeholder="Ví dụ: llama-3.1-8b-instant hoặc gemini-2.5-pro",
                    key="add_mod_id",
                )
                new_label = st.text_input(
                    "Tên hiển thị",
                    placeholder="Ví dụ: Groq Llama 3.1 8B",
                    key="add_mod_label",
                )
            with c2:
                new_tier = st.segmented_control(
                    "Nhóm tác vụ",
                    options=["fast", "balanced", "reasoning"],
                    default="balanced",
                    key="add_mod_tier",
                )
                new_caps = st.pills(
                    "Năng lực hỗ trợ",
                    options=["chat", "reasoning", "coding", "vision", "pdf", "web_grounding", "structured"],
                    default=["chat", "reasoning"],
                    selection_mode="multi",
                    key="add_mod_caps",
                )
                new_speed = st.slider("Điểm tốc độ", min_value=1, max_value=10, value=7, key="add_mod_speed")
                new_qual = st.slider("Điểm chất lượng", min_value=1, max_value=10, value=8, key="add_mod_qual")

            submitted = st.form_submit_button("Thêm / Cập nhật Model", type="primary", icon=":material/add:")
            if submitted:
                if not new_model_id.strip():
                    st.error("Vui lòng nhập mã model từ nhà cung cấp.")
                else:
                    model_router.upsert_model(
                        provider=new_prov,
                        model=new_model_id.strip(),
                        label=new_label.strip(),
                        tier=new_tier or "balanced",
                        capabilities=list(new_caps or ["chat"]),
                        speed_score=new_speed,
                        quality_score=new_qual,
                        enabled=True,
                        is_custom=True,
                    )
                    st.success(f"Đã lưu model `{new_prov}:{new_model_id.strip()}` vào hệ thống.")
                    st.rerun()

    with tab_agents:
        u_key_ag = _current_user_key()
        ag_sum = orchestrator.get_agent_monitoring_summary(user_key=u_key_ag)
        mc1, mc2, mc3 = st.columns(3, gap="small")
        mc1.metric("Tổng tác vụ Agent", ag_sum.get("total_tasks", 0))
        mc2.metric("Hoàn tất", ag_sum.get("by_status", {}).get("completed", 0))
        mc3.metric("Chờ người dùng / Tạm dừng", ag_sum.get("by_status", {}).get("waiting_user", 0) + ag_sum.get("by_status", {}).get("paused", 0))
        t_rows = orchestrator.list_tasks(user_key=u_key_ag, limit=15)
        if t_rows:
            df_tasks = pd.DataFrame(
                [
                    {
                        "ID": t["task_id"],
                        "Mục tiêu": str(t["goal"])[:60],
                        "Trạng thái": t["status"],
                        "Agent": " → ".join(t.get("agents") or []),
                        "Bước": f"{t.get('current_step', 0)}/{len(t.get('handoffs') or []) or len(t.get('agents') or [])}",
                        "Cập nhật": t.get("updated_at", ""),
                    }
                    for t in t_rows
                ]
            )
            st.dataframe(df_tasks, hide_index=True, height=220, alt="Danh sách tác vụ Multi-Agent đã lưu trạng thái")
            with st.container(horizontal=True, vertical_alignment="bottom"):
                sel_tid = st.selectbox(
                    "Chọn tác vụ",
                    options=[t["task_id"] for t in t_rows],
                    format_func=lambda x: next((f"[{t['status']}] {str(t['goal'])[:38]}" for t in t_rows if t["task_id"] == x), x),
                    key="mgr_agent_task_id",
                )
                if st.button("Tạm dừng / Đánh dấu chờ", key="mgr_pause_task_btn"):
                    orchestrator.update_task_state(sel_tid, user_key=u_key_ag, status="paused")
                    st.rerun(scope="fragment")
                if st.button("Xóa tác vụ", icon=":material/delete:", key="mgr_del_task_btn"):
                    orchestrator.delete_task(sel_tid, user_key=u_key_ag)
                    st.rerun(scope="fragment")
        else:
            st.info("Chưa có tác vụ Multi-Agent phức tạp nào được lưu.")

    with tab_logs:
        ev_rows = shared_store.list_recent_events(user_key=_current_user_key(), limit=40)
        if ev_rows:
            df_ev = pd.DataFrame(
                [
                    {
                        "Thời gian": e["created_at"],
                        "Mức": e["level"],
                        "Loại": e["category"],
                        "Nhà cung cấp": e["provider"] or "-",
                        "Model": e["model"] or "-",
                        "Nội dung": e["message"],
                    }
                    for e in ev_rows
                ]
            )
            st.dataframe(
                df_ev,
                hide_index=True,
                height=250,
                alt="Nhật ký lỗi, chuyển model dự phòng và thực thi công cụ đã che bí mật",
            )
        else:
            st.info("Chưa có sự kiện lỗi hoặc chuyển model nào được ghi nhận.")

    with tab_learn:
        u_key = _current_user_key()
        fb_stats = learning_engine.get_feedback_stats(user_key=u_key)
        c1, c2, c3, c4 = st.columns(4, gap="small")
        c1.metric("Tổng phản hồi", fb_stats.get("total", 0))
        c2.metric("Hài lòng", fb_stats.get("positive", 0))
        c3.metric("Chưa đạt", fb_stats.get("negative", 0))
        c4.metric("Điểm tự đánh giá TB", f"{fb_stats.get('avg_self_eval', 100)}/100")

        with st.container(horizontal=True, vertical_alignment="center"):
            if st.button("Phân tích phản hồi & Tạo đề xuất", type="primary", icon=":material/auto_fix_high:", key="learn_analyze_btn"):
                learning_engine.analyze_and_propose_improvements(user_key=u_key)
                st.rerun(scope="fragment")

        with st.form("add_lesson_form", border=True):
            st.markdown("**Thêm kinh nghiệm phản hồi mới (cần duyệt trước khi áp dụng)**")
            lc1, lc2 = st.columns([0.7, 0.3], gap="small")
            with lc1:
                les_title = st.text_input("Tiêu đề ngắn", placeholder="Ví dụ: Luôn giải thích ngắn gọn trước khi đưa code", key="les_title_in")
                les_txt = st.text_input("Quy tắc/kinh nghiệm", placeholder="Ví dụ: Không mở đầu dài dòng, trả lời thẳng trọng tâm.", key="les_text_in")
            with lc2:
                les_cat = st.selectbox("Nhóm", options=["prompt", "routing", "workflow"], key="les_cat_in")
            if st.form_submit_button("Thêm vào hàng chờ duyệt", icon=":material/add:", key="les_add_btn"):
                if not les_title.strip() or not les_txt.strip():
                    st.error("Vui lòng nhập đầy đủ tiêu đề và nội dung kinh nghiệm.")
                else:
                    learning_engine.add_lesson(
                        title=les_title.strip(),
                        lesson_text=les_txt.strip(),
                        category=les_cat,
                        user_key=u_key,
                        status="pending",
                    )
                    st.rerun(scope="fragment")

        lessons = learning_engine.list_lessons(user_key=u_key)
        if lessons:
            st.markdown("**Kinh nghiệm phản hồi (chỉ mục 'approved' mới được nạp vào hệ thống)**")
            for idx, les in enumerate(lessons[:10]):
                with st.container(border=True):
                    st.markdown(f"**[{les['status']}] {les['title']}** (`{les['category']}`)")
                    st.caption(les["lesson_text"])
                    with st.container(horizontal=True):
                        if les["status"] != "approved" and st.button("Duyệt", key=f"app_les_{les['id']}_{idx}", type="primary"):
                            learning_engine.set_lesson_status(les["id"], "approved", user_key=u_key)
                            st.rerun(scope="fragment")
                        if les["status"] != "rejected" and st.button("Từ chối", key=f"rej_les_{les['id']}_{idx}"):
                            learning_engine.set_lesson_status(les["id"], "rejected", user_key=u_key)
                            st.rerun(scope="fragment")
                        if st.button("Xóa", key=f"del_les_{les['id']}_{idx}"):
                            learning_engine.delete_lesson(les["id"], user_key=u_key)
                            st.rerun(scope="fragment")

        proposals = learning_engine.list_proposals(user_key=u_key)
        if proposals:
            st.markdown("**Đề xuất cải tiến chờ kiểm duyệt**")
            for idx, prop in enumerate(proposals[:6]):
                with st.container(border=True):
                    st.markdown(f"**[{prop['status']}] {prop['summary']}** (`{prop['target']}`)")
                    st.caption(prop["rationale"])
                    with st.container(horizontal=True):
                        if prop["status"] != "approved" and st.button("Chấp thuận", key=f"app_prop_{prop['id']}_{idx}", type="primary"):
                            learning_engine.set_proposal_status(prop["id"], "approved", user_key=u_key)
                            st.rerun(scope="fragment")
                        if prop["status"] != "rejected" and st.button("Bỏ qua", key=f"rej_prop_{prop['id']}_{idx}"):
                            learning_engine.set_proposal_status(prop["id"], "rejected", user_key=u_key)
                            st.rerun(scope="fragment")

        st.divider()
        st.markdown("**Sao lưu & Phục hồi dữ liệu SQLite + Lịch sử (.zip)**")
        bc1, bc2 = st.columns(2, gap="small")
        with bc1:
            st.download_button(
                "Tải bản sao lưu (.zip)",
                data=shared_store.export_backup_zip(DATA_DIR),
                file_name=f"vtus_backup_{datetime.now().strftime('%Y%m%d_%H%M')}.zip",
                mime="application/zip",
                icon=":material/download:",
                key="dl_backup_zip_btn",
                on_click="ignore",
            )
        with bc2:
            backup_up = st.file_uploader("Chọn file sao lưu .zip để khôi phục", type=["zip"], key="restore_zip_uploader")
            if backup_up is not None and st.button("Khôi phục từ .zip", type="secondary", icon=":material/restore:", key="restore_zip_btn"):
                r_res = shared_store.restore_backup_zip(backup_up.getvalue(), DATA_DIR)
                if r_res.get("ok"):
                    st.success(f"Đã khôi phục {r_res.get('restored_count', 0)} file dữ liệu.")
                    st.rerun()
                else:
                    st.error(r_res.get("error") or "Không thể khôi phục file sao lưu.")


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
        st.html(
            ui_theme.render_brand_header_html(
                mascot_id=str(st.session_state.get("ui_mascot", "iron_core")),
                effects_enabled=bool(st.session_state.get("ui_effects_enabled", True)),
                reduced_motion=bool(st.session_state.get("ui_reduced_motion", False)),
            )
        )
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

    if st.button(
        "Model & Agent",
        icon=":material/hub:",
        key="open_model_manager_btn",
        width="stretch",
        type="secondary",
    ):
        _open_model_manager_dialog()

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
    if picked_r and picked_r != st.session_state.get("reasoning_mode"):
        st.session_state.reasoning_mode = picked_r
        _persist_ui_settings()
    st.caption(reasoning.REASONING_MODES[st.session_state.reasoning_mode]["desc"])

    if st.session_state.reasoning_mode == "council":
        # Danh sách các model cụ thể (bỏ mục Auto) để người dùng tự chọn 2 model chấm chéo nhau
        concrete_models = {
            lbl: mid for lbl, mid in model_options.items() if mid != config.AUTO_MODEL_ID
        }
        c_ids = list(concrete_models.values())
        id_to_lbl = {mid: lbl for lbl, mid in concrete_models.items()}
        if c_ids:
            if st.session_state.get("council_model_1") not in c_ids:
                st.session_state.council_model_1 = c_ids[0]
            if st.session_state.get("council_model_2") not in c_ids:
                st.session_state.council_model_2 = c_ids[1] if len(c_ids) > 1 else c_ids[0]
            st.selectbox(
                "Hội đồng — Model 1",
                options=c_ids,
                format_func=lambda mid: id_to_lbl.get(mid, mid),
                key="council_model_1",
                on_change=_persist_ui_settings,
            )
            st.selectbox(
                "Hội đồng — Model 2",
                options=c_ids,
                format_func=lambda mid: id_to_lbl.get(mid, mid),
                key="council_model_2",
                on_change=_persist_ui_settings,
            )
            st.caption("Hai model đã chọn sẽ giải độc lập, tự chấm chéo lẫn nhau rồi tổng hợp kết quả tốt nhất.")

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
    if picked_s and picked_s != st.session_state.get("search_mode"):
        st.session_state.search_mode = picked_s
        _persist_ui_settings()
    if st.session_state.search_mode == "deep_research":
        st.caption("Kết hợp 2 nguồn/key tìm kiếm (Tavily + LangSearch) + 1 model thẩm định dữ liệu trước khi trả lời.")

    with st.expander("Tùy chỉnh & Giao diện", icon=":material/tune:", expanded=False):
        with st.container(horizontal=True, vertical_alignment="bottom"):
            ws_user = st.text_input(
                "Người dùng",
                value=_current_user_key(),
                key="ws_user_key_in",
                help="Mỗi người dùng có lịch sử hội thoại, hồ sơ và trí nhớ riêng biệt.",
            )
            if st.button("Chuyển", key="switch_user_key_btn", icon=":material/switch_account:"):
                new_ukey = storage._sanitize_user_key(ws_user)
                if new_ukey != _current_user_key():
                    st.session_state.active_user_key = new_ukey
                    st.session_state.user_profile = personalization.load_profile(user_key=new_ukey)
                    st.session_state.long_term_memory = str(storage.load_memory(user_key=new_ukey) or "").strip()
                    new_ui = personalization.load_ui_settings(user_key=new_ukey)
                    for _k, _v in new_ui.items():
                        st.session_state[_k] = _v
                    loaded = shared_store.list_sessions(user_key=new_ukey)
                    st.session_state.sessions, st.session_state.active_session_id = _ensure_startup_empty_session(loaded)
                    st.session_state._mem_legacy_synced = False
                    st.session_state.pending_mem_conflict = None
                    for _wk in ("prof_name", "prof_persona", "mem_input_box", "ws_user_key_in"):
                        st.session_state.pop(_wk, None)
                    st.rerun()

        prof = dict(st.session_state.user_profile)
        st.text_input(
            "Tên",
            value=prof.get("user_name", ""),
            key="prof_name",
            on_change=_auto_save_profile_and_memory,
        )
        persona_keys = list(personalization.PERSONA_PRESETS.keys())
        cur_persona = prof.get("persona", "personal")
        if cur_persona not in persona_keys:
            cur_persona = "personal"
        st.selectbox(
            "Vai trò trợ lý",
            options=persona_keys,
            index=persona_keys.index(cur_persona),
            format_func=lambda k: personalization.PERSONA_PRESETS[k]["label"],
            key="prof_persona",
            on_change=_auto_save_profile_and_memory,
        )
        st.text_area(
            "Trí nhớ dài hạn",
            value=st.session_state.long_term_memory,
            height=90,
            placeholder="Nhập thông tin hoặc sở thích muốn AI nhớ lâu dài...",
            key="mem_input_box",
            on_change=_auto_save_profile_and_memory,
        )
        st.caption(":material/cloud_done: Tự động ghi nhớ hồ sơ, trí nhớ và tùy chỉnh giao diện.")

        st.divider()
        st.toggle(
            "Hiện Trung tâm Điều phối Đa Mô Hình",
            key="show_command_hero",
            on_change=_persist_ui_settings,
        )
        st.selectbox(
            "Nhân vật AI",
            options=list(ui_theme.MASCOT_OPTIONS.keys()),
            format_func=lambda k: ui_theme.MASCOT_OPTIONS[k],
            key="ui_mascot",
            on_change=_persist_ui_settings,
        )
        st.toggle("Hiệu ứng LED & Kính mờ", key="ui_effects_enabled", on_change=_persist_ui_settings)
        st.toggle("Giảm chuyển động", key="ui_reduced_motion", on_change=_persist_ui_settings)
        st.toggle(
            "Hình nền động (Giáp năng lượng & Robot)",
            key="ui_wallpaper_enabled",
            on_change=_persist_ui_settings,
        )
        if st.session_state.get("ui_wallpaper_enabled", True):
            available_wps = ui_theme.get_available_wallpapers()
            wp_options = {"all": "Tự động luân phiên (Giáp & Robot)"}
            for w in available_wps:
                wp_options[w["id"]] = w["label"]
            if st.session_state.get("ui_wallpaper_preset") not in wp_options:
                st.session_state.ui_wallpaper_preset = "all"
            st.selectbox(
                "Bộ hình nền",
                options=list(wp_options.keys()),
                format_func=lambda k: wp_options[k],
                key="ui_wallpaper_preset",
                on_change=_persist_ui_settings,
            )
            st.slider(
                "Tốc độ đổi hình nền (giây)",
                min_value=8,
                max_value=40,
                step=2,
                key="ui_wallpaper_interval",
                on_change=_persist_ui_settings,
            )
            st.slider(
                "Độ dịu nền (dễ đọc chữ)",
                min_value=0.35,
                max_value=0.90,
                step=0.03,
                key="ui_wallpaper_opacity",
                on_change=_persist_ui_settings,
            )
            if st.session_state.get("ui_wallpaper_preset", "all") == "all":
                if st.button(
                    "Đổi hình nền kế tiếp",
                    icon=":material/wallpaper:",
                    width="stretch",
                    key="next_wallpaper_btn",
                ):
                    st.session_state.ui_wallpaper_offset = int(st.session_state.get("ui_wallpaper_offset", 0)) + 1
                    st.rerun()
        st.slider(
            "Độ sáng tạo (Temperature)",
            min_value=0.0,
            max_value=1.2,
            step=0.1,
            key="temperature",
            on_change=_persist_ui_settings,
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
    sess_filter = st.text_input(
        "Lọc phiên trò chuyện",
        type="search",
        placeholder="Tìm tên cuộc trò chuyện...",
        label_visibility="collapsed",
        key="sidebar_session_filter",
    ).strip().lower()
    with st.container(gap=None):
        for sess in list(st.session_state.sessions):
            if sess_filter and sess_filter not in sess["title"].lower():
                continue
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


def _process_chat_submission(raw_chat_input: Any) -> None:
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
        return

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

    with st.chat_message("user", avatar=":material/person:"):
        _render_message_content(user_msg_record)

    u_key = _current_user_key()
    if attached_docs:
        with st.spinner("Đang đọc tài liệu/hình ảnh..."):
            effective_prompt, file_status, media_parts = _prepare_prompt(base_query, attached_docs)
            for doc_file in attached_docs:
                dname = str(getattr(doc_file, "name", "") or "").lower()
                if not dname.endswith((".png", ".jpg", ".jpeg", ".webp", ".gif")):
                    ingest_res = knowledge_engine.ingest_uploaded_file(doc_file, user_key=u_key)
                    if ingest_res.get("ok") and not ingest_res.get("deduplicated"):
                        memory_engine.upsert_memory(
                            content=f"Đã nạp tài liệu '{ingest_res['filename']}' ({ingest_res['chunk_count']} đoạn) vào Kho kiến thức.",
                            tier="knowledge",
                            user_key=u_key,
                            resolve_conflicts="keep_both",
                            allow_short_bypass=True,
                        )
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

    # Truy xuất ngữ cảnh tài liệu từ Knowledge Engine (RAG bền vững) và phiên hiện tại
    retrieved_doc_ctx = ""
    if not attached_docs:
        kb_res = knowledge_engine.query_knowledge(
            base_query, user_key=u_key, top_k=5, max_chars=7000
        )
        if kb_res.get("ok") and kb_res.get("context_text"):
            retrieved_doc_ctx = str(kb_res["context_text"])
        else:
            existing_chunks = st.session_state.session_doc_chunks.get(current_session["id"]) or []
            if existing_chunks:
                retrieved_doc_ctx = personalization.retrieve_relevant_doc_chunks(
                    existing_chunks, query=base_query, top_k=5, max_chars=7000
                )

    unified_pkt = unified_context.assemble_unified_context(
        query=base_query,
        session_id=current_session["id"],
        user_key=u_key,
        fallback_history=_history_before_last_user(current_session["messages"]),
        legacy_memory_text=st.session_state.long_term_memory,
        profile=st.session_state.user_profile,
        doc_context=retrieved_doc_ctx,
        include_rag=False,
        active_word_title=str(st.session_state.get("word_doc_title") or ""),
        session_title=str(current_session.get("title") or ""),
    )
    st.session_state.working_memory_notes = unified_pkt.working_notes

    _run_assistant_turn(
        session=current_session,
        effective_prompt=effective_prompt,
        raw_user_query=base_query,
        selected_model=selected_model,
        long_term_memory=unified_pkt.memory_context,
        history_slice=unified_pkt.history_messages,
        media_parts=media_parts,
        doc_context=unified_pkt.doc_context,
    )
    st.rerun()


def _render_chat_body() -> None:
    sess_doc_names = st.session_state.session_doc_names.get(current_session["id"]) or []
    if sess_doc_names:
        st.caption(f":material/description: Tài liệu đang nhớ trong phiên: {', '.join(sess_doc_names)}")

    for idx_msg, msg in enumerate(current_session["messages"]):
        msg_role = msg["role"]
        msg_avatar = _get_vtus_chat_avatar() if msg_role == "assistant" else ":material/person:"
        with st.chat_message(msg_role, avatar=msg_avatar):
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
            retry_raw = st.session_state.get("last_failed_raw_query") or retry_prompt
            if not retry_prompt:
                for m in reversed(msgs):
                    if m.get("role") == "user" and (m.get("content") or "").strip():
                        retry_prompt = m["content"].strip()
                        retry_raw = retry_prompt
                        break
            if retry_prompt:
                st.session_state.last_failed_prompt = None
                st.session_state.last_failed_raw_query = None
                st.session_state.last_error = None
                _run_assistant_turn(
                    session=current_session,
                    effective_prompt=retry_prompt,
                    raw_user_query=retry_raw,
                    selected_model=selected_model,
                    long_term_memory=st.session_state.long_term_memory,
                    history_slice=_history_before_last_user(current_session["messages"]),
                )
                st.rerun()

    if not current_session["messages"] and bool(st.session_state.get("show_command_hero", True)):
        st.html(
            ui_theme.render_command_hero_html(
                mascot_id=str(st.session_state.get("ui_mascot", "iron_core")),
                effects_enabled=bool(st.session_state.get("ui_effects_enabled", True)),
                reduced_motion=bool(st.session_state.get("ui_reduced_motion", False)),
                active_model_label=str(st.session_state.get("model_label", "Auto")),
                search_label=reasoning.SEARCH_MODES.get(st.session_state.get("search_mode", "auto"), "Tự động"),
            )
        )


def _render_word_preview_panel(*, fullscreen: bool = False) -> None:
    is_fs = bool(fullscreen)
    doc_md = (st.session_state.get("word_doc_markdown") or "").strip()
    doc_title = (st.session_state.get("word_doc_title") or "").strip() or "Tài liệu VTUS AI"

    with st.container(border=True):
        # Header của khung Word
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
                "chọn nút **Mở trong Word** dưới bất kỳ câu trả lời nào, hoặc tải file `.docx` lên bên dưới.",
                icon=":material/info:",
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
                "Hoặc tải lên file .docx để xem trước và chỉnh sửa trực tiếp",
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

        # Thanh công cụ tài liệu Word (Tiêu đề, Mẫu, Font chữ, Cỡ chữ, Tải .docx)
        ctrl_cols = st.columns([0.46, 0.30, 0.24], vertical_alignment="bottom", gap="small")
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

        font_cols = st.columns([0.65, 0.35], vertical_alignment="bottom", gap="small")
        font_names = list(WORD_FONT_OPTIONS.keys())
        cur_font = str(st.session_state.get("word_font_family", "Times New Roman"))
        if cur_font not in font_names:
            cur_font = "Times New Roman"
        with font_cols[0]:
            picked_font = st.selectbox(
                "Font chữ (chuẩn .docx)",
                options=font_names,
                index=font_names.index(cur_font),
                format_func=lambda f: WORD_FONT_OPTIONS[f]["label"],
                key="word_font_family",
            )
        cur_size = float(st.session_state.get("word_font_size", 13))
        if cur_size not in WORD_FONT_SIZES:
            cur_size = 13
        with font_cols[1]:
            picked_size = st.selectbox(
                "Cỡ chữ (pt)",
                options=WORD_FONT_SIZES,
                index=WORD_FONT_SIZES.index(cur_size),
                format_func=lambda s: f"{s:g} pt",
                key="word_font_size",
            )

        with ctrl_cols[2]:
            docx_bytes = markdown_to_docx_bytes(
                doc_md,
                default_title=doc_title,
                style_preset=st.session_state.get("word_style_preset", "classic"),
                include_header_footer=bool(st.session_state.get("word_include_hf", True)),
                font_family=picked_font,
                font_size_pt=float(picked_size),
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
            ["Xem trước A4", "Mã Markdown", "Song song"]
            if is_fs
            else ["Xem trước A4", "Mã Markdown"]
        )
        cur_view = st.session_state.get("word_view_mode", "Xem trước A4")
        if cur_view == "Chỉnh sửa":
            cur_view = "Xem trước A4"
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
            f"{picked_font} {picked_size:g}pt · {stats['words']} từ · {stats['headings']} đề mục · ~{stats['est_pages']} trang A4"
        )

        active_view = st.session_state.word_view_mode
        preview_height = 640 if is_fs else 520
        eff_font_css = WORD_FONT_OPTIONS[picked_font]["css_font"]
        eff_line_spacing = float(
            WORD_STYLE_PRESETS.get(st.session_state.get("word_style_preset", "classic"), WORD_STYLE_PRESETS["classic"])["line_spacing"]
        )
        a4_rev_key = f"{hash(doc_md)}_{picked_font}_{picked_size}_{st.session_state.get('word_a4_rev', 0)}"

        def _on_a4_edit() -> None:
            comp_state = st.session_state.get("vtus_a4_editor")
            new_md = getattr(comp_state, "doc_md", None) if comp_state is not None else None
            if isinstance(new_md, dict):
                new_md = new_md.get("doc_md")
            if isinstance(new_md, str) and new_md.strip():
                st.session_state.word_doc_markdown = new_md.strip()
                st.session_state.word_editor_text = new_md.strip()

        if active_view in ("Mã Markdown", "Song song"):
            if st.session_state.get("word_editor_text") != doc_md:
                st.session_state.word_editor_text = doc_md

        if active_view == "Song song" and is_fs:
            ed_col, pv_col = st.columns([0.44, 0.56], gap="medium")
            with ed_col:
                st.text_area(
                    "Nội dung Markdown",
                    height=preview_height,
                    key="word_editor_text",
                    on_change=_sync_word_editor,
                )
            with pv_col:
                edited_md = render_editable_a4_sheet(
                    body_html=markdown_to_body_html(doc_md, title=doc_title),
                    title=doc_title,
                    font_css=eff_font_css,
                    font_size_pt=float(picked_size),
                    line_spacing=eff_line_spacing,
                    include_hf=bool(st.session_state.get("word_include_hf", True)),
                    words=stats["words"],
                    est_pages=stats["est_pages"],
                    height=preview_height,
                    rev_key=a4_rev_key,
                    key="vtus_a4_editor_split",
                    on_doc_md_change=_on_a4_edit,
                )
                if edited_md and edited_md != doc_md:
                    st.session_state.word_doc_markdown = edited_md
                    st.session_state.word_editor_text = edited_md
        elif active_view == "Mã Markdown":
            st.text_area(
                "Chỉnh sửa mã Markdown thô",
                height=preview_height,
                key="word_editor_text",
                on_change=_sync_word_editor,
            )
        else:
            edited_md = render_editable_a4_sheet(
                body_html=markdown_to_body_html(doc_md, title=doc_title),
                title=doc_title,
                font_css=eff_font_css,
                font_size_pt=float(picked_size),
                line_spacing=eff_line_spacing,
                include_hf=bool(st.session_state.get("word_include_hf", True)),
                words=stats["words"],
                est_pages=stats["est_pages"],
                height=preview_height,
                rev_key=a4_rev_key,
                key="vtus_a4_editor",
                on_doc_md_change=_on_a4_edit,
            )
            if edited_md and edited_md != doc_md:
                st.session_state.word_doc_markdown = edited_md
                st.session_state.word_editor_text = edited_md


# ----------------------------------------------------------------------
# Thanh tiêu đề Workspace & Bố cục 2 khung (Kéo giãn / Đóng-Mở / Toàn màn hình)
# ----------------------------------------------------------------------
word_open = bool(st.session_state.get("word_pane_open", False))
word_fullscreen = bool(st.session_state.get("word_fullscreen", False)) and word_open
has_word_doc = bool((st.session_state.get("word_doc_markdown") or "").strip())

hdr_left, hdr_right = st.columns([0.66, 0.34], vertical_alignment="center")
with hdr_left:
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
        else:
            st.badge("Web: Tắt", icon=":material/public_off:", color="gray")

with hdr_right:
    with st.container(horizontal=True, horizontal_alignment="right", vertical_alignment="center", gap="xsmall"):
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
                "Thu gọn" if word_fullscreen else "Toàn màn hình",
                icon=":material/fullscreen_exit:" if word_fullscreen else ":material/fullscreen:",
                key="top_toggle_fullscreen",
                type="secondary",
                on_click=_toggle_word_fullscreen,
            )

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
                _process_chat_submission(raw_chat_input)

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
        _process_chat_submission(raw_chat_input)
