from __future__ import annotations

from datetime import datetime
import base64
import json
from pathlib import Path
import queue
import re
import threading
import time
from typing import Any
import uuid

import pandas as pd
import streamlit as st

from modules import (
    artifact_viewer,
    assistants,
    auth_gate,
    brain,
    cloud_sync,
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
    storage,
    ui_theme,
    unified_context,
    voice_input,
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

auth_gate.render_auth_gate_if_needed()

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
    cleaned = shared_store.clean_session_title(first_user_msg)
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
    st.session_state.word_a4_rev = int(st.session_state.get("word_a4_rev", 0)) + 1
    if open_pane:
        st.session_state.word_pane_open = True
        st.session_state.right_pane_mode = "word"


def _open_artifact_in_pane(artifact: dict[str, Any]) -> None:
    st.session_state.active_artifact = dict(artifact)
    st.session_state.right_pane_mode = "artifact"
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


def _render_message_content(msg: dict, msg_key: str = "", msg_index: int = -1) -> None:
    if msg.get("role") == "assistant":
        _render_thinking_replay(msg)

    if msg.get("web_note"):
        st.caption(f":material/public: {msg['web_note']}")

    content = msg.get("content") or ""
    if content:
        st.markdown(_fix_latex_format(content))

    uid_any = msg.get("id") or msg_key or str(abs(hash(content)))
    if msg.get("role") == "user" and content.strip() and msg_index >= 0:
        with st.container(horizontal=True, vertical_alignment="center", gap="xsmall"):
            with st.popover("", icon=":material/content_copy:", help="Sao chép câu hỏi"):
                st.code(content, language="markdown", wrap_lines=True)
            if st.button(
                "",
                icon=":material/edit:",
                key=f"edit_msg_btn_{uid_any}_{msg_index}",
                type="tertiary",
                help="Sửa câu hỏi & chạy lại",
            ):
                st.session_state.editing_msg_id = str(msg.get("id") or "")
                st.rerun()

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
        msg_artifacts = artifact_viewer.extract_artifacts_from_markdown(content)
        with st.container(horizontal=True, vertical_alignment="center"):
            with st.popover("", icon=":material/content_copy:", help="Sao chép câu trả lời"):
                st.code(content, language="markdown", wrap_lines=True)
            if msg_index >= 0 and st.button(
                "",
                icon=":material/refresh:",
                key=f"regen_msg_{uid}_{msg_index}",
                type="tertiary",
                help="Tạo lại bằng model đang chọn",
            ):
                st.session_state.pending_regenerate_index = msg_index
                st.rerun()
            if msg_artifacts:
                st.button(
                    "Xem Artifact",
                    icon=":material/preview:",
                    key=f"art_btn_{uid}",
                    type="secondary",
                    on_click=_open_artifact_in_pane,
                    args=(msg_artifacts[0],),
                    help="Xem trước HTML / SVG / CSV / Code ở khung bên phải",
                )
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
            if msg.get("export_txt"):
                txt_title = msg.get("txt_title") or msg.get("word_title") or "tai_lieu_vtus_ai"
                txt_bytes = doc_generator.create_txt_bytes(content, title="")
                txt_fname = suggest_word_filename(txt_title).replace(".docx", ".txt")
                if not txt_fname.lower().endswith(".txt"):
                    txt_fname += ".txt"
                st.download_button(
                    label="Tải .txt",
                    data=txt_bytes,
                    file_name=txt_fname,
                    mime="text/plain; charset=utf-8",
                    icon=":material/description:",
                    key=f"dl_txt_{uid}",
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
            m_tag = str(msg["model_used"])
            if msg.get("manual_strict"):
                m_tag += " (chọn thủ công)"
            meta_bits.append(m_tag)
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
    active_ast = assistants.get_assistant(
        str(st.session_state.get("active_assistant_id") or "default"),
        user_key=user_key,
    )
    if active_ast.get("system_prompt"):
        persona_inst = (
            f"{persona_inst}\n\n[Trợ lý chuyên biệt: {active_ast['name']}]\n{active_ast['system_prompt']}".strip()
        )

    active_word_md = (st.session_state.get("word_doc_markdown") or "").strip()
    is_word_edit = wants_word_edit(raw_user_query, has_active_doc=bool(active_word_md))
    is_word_request = wants_word_file(raw_user_query) or is_word_edit
    wants_pdf_export = bool(re.search(r"\b(?:xuất|tạo|làm)\s+(?:file\s+)?pdf\b", raw_user_query, re.IGNORECASE))
    wants_txt_export = bool(
        re.search(
            r"(?:\b(?:xuất|tạo|làm|tải|ghi|chuyển|đưa|lưu|soạn)\b.{0,30}"
            r"(?:\.txt\b|\bfile\s*txt\b|\btệp\s*txt\b|\bvăn\s*bản\s*txt\b|\bplain\s*text\b)|^\s*\.txt\b)",
            raw_user_query,
            re.IGNORECASE,
        )
    )
    session_id = str(session.get("id") or "")
    session_title = str(session.get("title") or "")
    active_word_title = str(st.session_state.get("word_doc_title") or "")

    prompt_for_model = effective_prompt
    if reasoning_mode != "fast" or is_word_request or wants_txt_export:
        prompt_for_model += (
            "\n\n[Hệ thống: Dùng Markdown thuần để xuống dòng. TUYỆT ĐỐI KHÔNG tự chèn thẻ HTML <br>, <br/>, <br />, "
            "<sub> hoặc <sup> (trong bảng Markdown hãy dùng dấu `; ` hoặc ` / `). "
            "CẤM sinh LaTeX lỗi: không để thiếu dấu `$` đóng/mở, không double-escape `\\\\frac`/`\\\\alpha`, "
            "không viết lệnh LaTeX rời ngoài `$...$`/`$$...$$`, và không nhét tiếng Việt có dấu vào `\\text{...}`.]"
        )
    if wants_txt_export and not is_word_request:
        prompt_for_model += (
            "\n\n[Hệ thống: Người dùng yêu cầu xuất định dạng .txt (plain text). "
            "Hãy trả thẳng nội dung văn bản thuần UTF-8 sạch, sẵn sàng lưu thành file .txt: "
            "KHÔNG dùng cú pháp Markdown (#, **, *, `, bảng |...|), KHÔNG chèn thẻ HTML hay LaTeX thô. "
            "Dùng xuống dòng rõ ràng, đánh số 1. 2. 3. hoặc dấu gạch đầu dòng '-' nếu cần liệt kê. "
            "Ứng dụng sẽ tự tạo nút tải file .txt trực tiếp từ câu trả lời của bạn.]"
        )
    if is_word_request:
        prompt_for_model += (
            "\n\n[Hệ thống: Ứng dụng có khung xem trước A4 và xuất trực tiếp file Word (.docx) ở bên phải. "
            "Hãy viết thẳng nội dung tài liệu hoàn chỉnh bằng Markdown chuẩn (# tiêu đề chính, ## mục lớn, "
            "bảng Markdown nếu có số liệu, gạch đầu dòng rõ ràng). Với công thức và kí hiệu toán học trong tài liệu Word, "
            "ƯU TIÊN viết trực tiếp kí hiệu Unicode sạch (α, β, Δ, ≤, ≥, ≠, ≈, ×, ÷, ±, √, ∑, ∫, ∞, →, ⇒, ², ³, ₀, ₁, ₂, °) "
            "thay vì LaTeX thô để xuất `.docx` đẹp tuyệt đối. KHÔNG từ chối và KHÔNG viết code Python tạo file "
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
        if turn_meta.get("manual_strict"):
            record["manual_strict"] = True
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
        if wants_txt_export:
            doc_title = shared_store.clean_session_title(
                extract_word_title_and_body(reply)[0],
                default="tai_lieu_vtus_ai",
            )
            record["export_txt"] = True
            record["txt_title"] = doc_title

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

    # Tự khôi phục 1 lần từ GitHub Private Gist nếu bật đồng bộ Cloud và DB local còn trống
    if (
        cloud_sync.is_cloud_sync_enabled()
        and not st.session_state.get("_cloud_restore_checked", False)
    ):
        st.session_state._cloud_restore_checked = True
        local_db = config.SHARED_DB
        db_empty = (not local_db.is_file()) or local_db.stat().st_size < 4096
        if db_empty:
            r_cloud = cloud_sync.pull_backup_from_gist(config.DATA_DIR)
            if r_cloud.get("ok"):
                st.session_state.flash_notes = list(st.session_state.get("flash_notes") or []) + [
                    ":material/cloud_download: Đã tự động khôi phục dữ liệu từ bản sao lưu Cloud."
                ]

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
    st.session_state.setdefault("word_use_omml", True)
    st.session_state.setdefault("word_view_mode", "Xem trước A4")
    st.session_state.setdefault("word_a4_rev", 0)
    st.session_state.setdefault("_last_deleted_word_doc", None)
    st.session_state.setdefault("active_assistant_id", "default")
    st.session_state.setdefault("editing_msg_id", None)
    st.session_state.setdefault("pending_regenerate_index", None)
    st.session_state.setdefault("pending_delete_sess_id", None)
    st.session_state.setdefault("pending_rename_sess_id", None)
    st.session_state.setdefault("right_pane_mode", "word")
    st.session_state.setdefault("active_artifact", None)
    st.session_state.setdefault("last_audio_sig", "")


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


@st.dialog("Quản lý Model & Hiệu năng", width="large", icon=":material/hub:")
def _open_model_manager_dialog() -> None:
    with brain._STATE_LOCK:
        cd_snapshot = dict(brain._COOLDOWN)

    tab_models, tab_providers, tab_assistants, tab_add, tab_agents, tab_logs, tab_learn = st.tabs(
        [
            "Model hoạt động",
            "Nhà cung cấp",
            "Trợ lý cá nhân",
            "Thêm Model",
            "Agent & Tác vụ",
            "Nhật ký",
            "Sao lưu & Học tập",
        ]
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

    with tab_assistants:
        u_key_ast = _current_user_key()
        all_asts = assistants.list_assistants(user_key=u_key_ast)
        st.caption("Tạo các trợ lý con (Projects / Gems) của riêng bạn với chỉ dẫn, chế độ suy luận và tìm kiếm riêng.")
        for a in all_asts:
            with st.container(border=True):
                ac1, ac2 = st.columns([0.8, 0.2], vertical_alignment="center")
                with ac1:
                    st.markdown(f"{a['icon']} **{a['name']}**" + (" *(cá nhân)*" if a.get("is_custom") else " *(mặc định)*"))
                    if a.get("description"):
                        st.caption(a["description"])
                with ac2:
                    if a.get("is_custom") and st.button("Xóa", key=f"del_ast_{a['id']}", icon=":material/delete:", type="tertiary"):
                        assistants.delete_assistant(a["id"], user_key=u_key_ast)
                        if st.session_state.get("active_assistant_id") == a["id"]:
                            st.session_state.active_assistant_id = "default"
                        st.rerun(scope="fragment")
        with st.form("add_custom_assistant_form", border=True):
            st.markdown("**Tạo trợ lý cá nhân mới**")
            ast_name = st.text_input("Tên trợ lý", placeholder="Ví dụ: Ôn thi IELTS, Kế toán gia đình...", key="ast_new_name")
            ast_desc = st.text_input("Mô tả ngắn", placeholder="Mục đích sử dụng chính", key="ast_new_desc")
            ast_prompt = st.text_area("Chỉ dẫn riêng (System Prompt)", placeholder="Ví dụ: Luôn giải thích ngắn gọn bằng tiếng Việt kèm ví dụ thực tế...", height=90, key="ast_new_prompt")
            ac_r, ac_s = st.columns(2, gap="small")
            with ac_r:
                ast_rm = st.selectbox("Suy luận mặc định", options=["", "fast", "balanced", "council"], format_func=lambda k: "Giữ hiện tại" if not k else reasoning.REASONING_MODES[k]["label"], key="ast_new_rm")
            with ac_s:
                ast_sm = st.selectbox("Tìm kiếm mặc định", options=["", "auto", "off", "deep_research"], format_func=lambda k: "Giữ hiện tại" if not k else reasoning.SEARCH_MODES[k], key="ast_new_sm")
            if st.form_submit_button("Lưu trợ lý mới", type="primary", icon=":material/add:"):
                if not ast_name.strip() or not ast_prompt.strip():
                    st.error("Vui lòng nhập tên và chỉ dẫn riêng cho trợ lý.")
                else:
                    created = assistants.upsert_assistant(
                        name=ast_name.strip(),
                        description=ast_desc.strip(),
                        system_prompt=ast_prompt.strip(),
                        reasoning_mode=ast_rm,
                        search_mode=ast_sm,
                        user_key=u_key_ast,
                    )
                    st.session_state.active_assistant_id = created["id"]
                    st.success(f"Đã tạo trợ lý '{created['name']}'.")
                    st.rerun(scope="fragment")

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
        cs = cloud_sync.get_cloud_sync_status()
        st.markdown("**Đồng bộ sao lưu đám mây (GitHub Private Gist)**")
        if cs["enabled"]:
            st.success(f"Đã kết nối {cs['provider']} · tệp `{cs['filename']}`", icon=":material/cloud_done:")
            sc1, sc2 = st.columns(2, gap="small")
            with sc1:
                if st.button("Đẩy bản sao lưu lên Cloud", icon=":material/cloud_upload:", key="cloud_push_btn", type="primary", width="stretch"):
                    res_p = cloud_sync.push_backup_to_gist(DATA_DIR)
                    if res_p.get("ok"):
                        st.success(f"Đã sao lưu {res_p['bytes']:,} bytes lúc {res_p['timestamp']}.")
                    else:
                        st.error(res_p.get("error") or "Không thể đẩy bản sao lưu.")
            with sc2:
                if st.button("Khôi phục từ Cloud", icon=":material/cloud_download:", key="cloud_pull_btn", width="stretch"):
                    res_g = cloud_sync.pull_backup_from_gist(DATA_DIR)
                    if res_g.get("ok"):
                        st.success(f"Đã khôi phục {len(res_g.get('restored') or [])} tệp từ Cloud.")
                        st.rerun()
                    else:
                        st.error(res_g.get("error") or "Không thể khôi phục từ Cloud.")
        else:
            st.caption(
                "Để không bao giờ mất lịch sử khi Streamlit Cloud khởi động lại/redeploy, hãy thêm "
                "`VTUS_BACKUP_GITHUB_TOKEN` và `VTUS_BACKUP_GIST_ID` (một Private Gist miễn phí) vào Secrets."
            )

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
                    st.success(f"Đã khôi phục {len(r_res.get('restored') or [])} file dữ liệu.")
                    st.rerun()
                else:
                    st.error(r_res.get("error") or "Không thể khôi phục file sao lưu.")

        st.divider()
        with st.expander("Học từ phản hồi (tùy chọn nâng cao)", icon=":material/auto_fix_high:", expanded=False):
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
            if auth_gate.is_auth_enabled():
                st.divider()
                if st.button("Khóa VTUS AI", icon=":material/lock:", key="sidebar_lock_app_btn", width="stretch"):
                    auth_gate.lock_session()
                    st.rerun()

    ast_list = assistants.list_assistants(user_key=_current_user_key())
    ast_ids = [a["id"] for a in ast_list]
    ast_map = {a["id"]: a for a in ast_list}
    if st.session_state.get("active_assistant_id") not in ast_ids:
        st.session_state.active_assistant_id = "default"
    prev_ast_id = st.session_state.get("active_assistant_id", "default")
    picked_ast_id = st.selectbox(
        "Trợ lý cá nhân",
        options=ast_ids,
        index=ast_ids.index(prev_ast_id),
        format_func=lambda aid: ast_map[aid]["name"],
        key="active_assistant_picker",
        help="Chọn trợ lý chuyên biệt (quản lý thêm trong nút Model & Agent → Trợ lý cá nhân).",
    )
    if picked_ast_id != prev_ast_id:
        st.session_state.active_assistant_id = picked_ast_id
        chosen = ast_map[picked_ast_id]
        if chosen.get("reasoning_mode") in reasoning.REASONING_MODES:
            st.session_state.reasoning_mode = chosen["reasoning_mode"]
        if chosen.get("search_mode") in reasoning.SEARCH_MODES:
            st.session_state.search_mode = chosen["search_mode"]
        _persist_ui_settings()
        st.rerun()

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
        if selected_model == config.AUTO_MODEL_ID:
            st.warning("Chưa có API key nào sẵn sàng. Vui lòng kiểm tra cấu hình.")
        else:
            st.warning("Chưa có API key cho model đã chọn. Chế độ thủ công sẽ KHÔNG tự đổi model; hãy gắn key hoặc chuyển về Auto (Thông minh).")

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
        filtered_sessions = [
            s
            for s in list(st.session_state.sessions)
            if not sess_filter or sess_filter in s["title"].lower()
        ]
        grouped = shared_store.group_sessions_by_time(filtered_sessions)
        for group_label, group_items in grouped:
            st.caption(group_label)
            for sess in group_items:
                sess_id = sess["id"]
                is_active = sess_id == current_session["id"]
                is_pinned = bool(sess.get("pinned"))
                pin_prefix = "📌 " if is_pinned else ""
                btn_label = f"{pin_prefix}{sess['title']} ({len(sess['messages'])})"

                col_open, col_menu = st.columns([0.84, 0.16], gap="xxsmall")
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
                            st.session_state.editing_msg_id = None
                            st.rerun()
                with col_menu:
                    with st.popover("", icon=":material/more_horiz:", help="Ghim, đổi tên hoặc xóa"):
                        if st.button(
                            "Bỏ ghim" if is_pinned else "Ghim lên đầu",
                            icon=":material/keep_off:" if is_pinned else ":material/push_pin:",
                            key=f"pin_sess_{sess_id}",
                            width="stretch",
                        ):
                            shared_store.set_session_pinned(
                                sess_id, not is_pinned, user_key=_current_user_key()
                            )
                            sess["pinned"] = not is_pinned
                            st.rerun()
                        new_name_val = st.text_input(
                            "Đổi tên phiên",
                            value=sess["title"],
                            key=f"rename_in_{sess_id}",
                        )
                        if st.button(
                            "Lưu tên mới",
                            icon=":material/check:",
                            key=f"rename_save_{sess_id}",
                            width="stretch",
                        ):
                            updated_t = shared_store.rename_session(
                                sess_id, new_name_val, user_key=_current_user_key()
                            )
                            sess["title"] = updated_t
                            st.rerun()
                        st.divider()
                        if st.session_state.get("pending_delete_sess_id") == sess_id:
                            st.caption("Chắc chắn xóa phiên này?")
                            dc1, dc2 = st.columns(2, gap="xsmall")
                            with dc1:
                                if st.button("Xóa", key=f"confirm_del_{sess_id}", type="primary", width="stretch"):
                                    st.session_state.pending_delete_sess_id = None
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
                            with dc2:
                                if st.button("Hủy", key=f"cancel_del_{sess_id}", width="stretch"):
                                    st.session_state.pending_delete_sess_id = None
                                    st.rerun()
                        else:
                            if st.button(
                                "Xóa phiên",
                                icon=":material/delete:",
                                key=f"del_sess_{sess_id}",
                                width="stretch",
                            ):
                                st.session_state.pending_delete_sess_id = sess_id
                                st.rerun()


# ----------------------------------------------------------------------
# Các hàm dựng khu vực Chat (trái) và khung Xem trước Word (phải)
# ----------------------------------------------------------------------
def _render_chat_input_widget() -> Any:
    placeholder = (
        "Hỏi VTUS AI, đính kèm tài liệu/ảnh, ghi âm giọng nói, hoặc yêu cầu tạo/sửa file Word..."
    )
    try:
        return st.chat_input(
            placeholder,
            accept_file="multiple",
            file_type=ALLOWED_UPLOAD_TYPES,
            accept_audio=True,
            submit_mode="stop",
            key="vtus_chat_input",
        )
    except TypeError:
        try:
            return st.chat_input(
                placeholder,
                accept_file="multiple",
                file_type=ALLOWED_UPLOAD_TYPES,
                submit_mode="stop",
                key="vtus_chat_input",
            )
        except TypeError:
            return st.chat_input("Nhập câu hỏi cho VTUS AI...", key="vtus_chat_input")


def _process_chat_submission(raw_chat_input: Any) -> None:
    typed_prompt = ""
    attached_docs: list = []
    audio_file = None
    if raw_chat_input is not None:
        if hasattr(raw_chat_input, "text"):
            typed_prompt = (raw_chat_input.text or "").strip()
            attached_docs = list(getattr(raw_chat_input, "files", None) or [])
            audio_file = getattr(raw_chat_input, "audio", None)
        else:
            typed_prompt = str(raw_chat_input).strip()

    if audio_file is not None:
        try:
            a_bytes = bytes(audio_file.getvalue() or b"")
            a_name = str(getattr(audio_file, "name", "voice.wav") or "voice.wav")
            a_type = str(getattr(audio_file, "type", "audio/wav") or "audio/wav")
            a_sig = f"{len(a_bytes)}:{hash(a_bytes[:256])}"
            if a_bytes and a_sig != st.session_state.get("last_audio_sig", ""):
                st.session_state.last_audio_sig = a_sig
                with st.spinner("Đang chuyển giọng nói thành văn bản..."):
                    stt = voice_input.transcribe_audio_bytes(
                        a_bytes, filename=a_name, mime_type=a_type, language="vi"
                    )
                if stt.get("ok") and stt.get("text"):
                    typed_prompt = (
                        f"{typed_prompt}\n{stt['text']}".strip()
                        if typed_prompt
                        else str(stt["text"]).strip()
                    )
                    st.session_state.flash_notes.append(
                        f":material/mic: Đã nhận diện giọng nói qua {stt.get('provider', 'STT')}"
                    )
                else:
                    st.warning(stt.get("error") or "Không thể chuyển giọng nói thành văn bản.")
        except Exception as exc:  # noqa: BLE001
            st.warning(f"Lỗi xử lý ghi âm: {redact_secrets(str(exc), config.all_configured_secrets())}")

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
            if (
                msg_role == "user"
                and st.session_state.get("editing_msg_id")
                and str(msg.get("id") or "") == str(st.session_state.get("editing_msg_id"))
            ):
                edited_q = st.text_area(
                    "Sửa câu hỏi",
                    value=str(msg.get("content") or ""),
                    key=f"edit_ta_{msg.get('id')}_{idx_msg}",
                    height=100,
                )
                ec1, ec2 = st.columns([0.5, 0.5], gap="xsmall")
                with ec1:
                    if st.button("Lưu & Gửi lại", key=f"edit_save_{idx_msg}", type="primary", width="stretch"):
                        new_q = edited_q.strip()
                        if new_q:
                            current_session["messages"] = current_session["messages"][:idx_msg]
                            st.session_state.editing_msg_id = None
                            st.session_state.pending_prompt = new_q
                            _save_session_record(current_session)
                            st.rerun()
                with ec2:
                    if st.button("Hủy", key=f"edit_cancel_{idx_msg}", width="stretch"):
                        st.session_state.editing_msg_id = None
                        st.rerun()
            else:
                _render_message_content(msg, msg_key=f"{current_session['id']}_{idx_msg}", msg_index=idx_msg)

    # Xử lý Tạo lại (Regenerate) một câu trả lời đã chọn
    regen_idx = st.session_state.pop("pending_regenerate_index", None)
    if isinstance(regen_idx, int) and 0 <= regen_idx < len(current_session["messages"]):
        prev_user_q = ""
        user_cut = regen_idx
        for back in range(regen_idx - 1, -1, -1):
            if current_session["messages"][back].get("role") == "user":
                prev_user_q = str(current_session["messages"][back].get("content") or "").strip()
                user_cut = back + 1
                break
        if prev_user_q:
            current_session["messages"] = current_session["messages"][:user_cut]
            _save_session_record(current_session)
            u_key = _current_user_key()
            unified_pkt = unified_context.assemble_unified_context(
                query=prev_user_q,
                session_id=current_session["id"],
                user_key=u_key,
                fallback_history=_history_before_last_user(current_session["messages"]),
                legacy_memory_text=st.session_state.long_term_memory,
                profile=st.session_state.user_profile,
                doc_context="",
                include_rag=False,
                active_word_title=str(st.session_state.get("word_doc_title") or ""),
                session_title=str(current_session.get("title") or ""),
            )
            _run_assistant_turn(
                session=current_session,
                effective_prompt=prev_user_q,
                raw_user_query=prev_user_q,
                selected_model=selected_model,
                long_term_memory=unified_pkt.memory_context,
                history_slice=unified_pkt.history_messages,
                doc_context=unified_pkt.doc_context,
            )
            st.rerun()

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


def _render_artifact_panel(*, fullscreen: bool = False) -> None:
    art = st.session_state.get("active_artifact")
    if not isinstance(art, dict) or not art.get("content"):
        st.info("Chưa có Artifact nào được chọn. Bấm nút **Xem Artifact** dưới câu trả lời có HTML, SVG, CSV, JSON hoặc Python.")
        return
    st.caption(f"Đang xem trước: **{art.get('label', 'Artifact')}**")
    lang = str(art.get("lang") or "html").lower()
    body = str(art.get("content") or "")
    h = 680 if fullscreen else 520

    if lang in ("html", "svg"):
        wrapped = artifact_viewer.build_sandboxed_html(art)
        uri = artifact_viewer.html_to_data_uri(wrapped)
        try:
            st.iframe(uri, width="stretch", height=h, alt=f"Xem trước {art.get('label', 'Artifact')}")
        except Exception:
            st.code(body, language=lang, wrap_lines=True)
    elif lang in ("csv", "tsv"):
        delim = "\t" if lang == "tsv" else ","
        rows = artifact_viewer.parse_csv_rows(body, delimiter=delim)
        if rows:
            df_art = pd.DataFrame(rows[1:], columns=rows[0])
            st.dataframe(df_art, hide_index=True, height=h, alt=f"Bảng dữ liệu {art.get('label', 'CSV')}")
        else:
            st.code(body, language="text", wrap_lines=True)
    else:
        st.code(body, language=lang if lang in ("json", "python") else "text", wrap_lines=True)

    st.download_button(
        label=f"Tải {art.get('ext', '.txt')}",
        data=body.encode("utf-8"),
        file_name=artifact_viewer.suggest_artifact_filename(art),
        mime=str(art.get("mime") or "text/plain"),
        icon=":material/download:",
        key=f"dl_art_{art.get('id', '1')}",
        type="secondary",
        on_click="ignore",
    )


def _render_word_preview_panel(*, fullscreen: bool = False) -> None:
    is_fs = bool(fullscreen)
    doc_md = (st.session_state.get("word_doc_markdown") or "").strip()
    doc_title = (st.session_state.get("word_doc_title") or "").strip() or "Tài liệu VTUS AI"
    pane_mode = str(st.session_state.get("right_pane_mode") or "word")
    has_artifact = isinstance(st.session_state.get("active_artifact"), dict) and bool(
        (st.session_state.get("active_artifact") or {}).get("content")
    )

    with st.container(border=True):
        # Header của khung phải (Word Studio / Artifact Canvas)
        with st.container(horizontal=True, horizontal_alignment="distribute", vertical_alignment="center"):
            st.subheader(
                "Artifact / Canvas" if pane_mode == "artifact" else "Xem trước tài liệu Word",
                icon=":material/preview:" if pane_mode == "artifact" else ":material/description:",
                anchor=False,
            )
            with st.container(horizontal=True, vertical_alignment="center", gap="xsmall"):
                if has_artifact:
                    sw = st.segmented_control(
                        "Chế độ khung phải",
                        options=["word", "artifact"],
                        format_func=lambda k: "Word" if k == "word" else "Artifact",
                        default=pane_mode if pane_mode in ("word", "artifact") else "word",
                        label_visibility="collapsed",
                        key="right_pane_mode_ctrl",
                    )
                    if sw and sw != pane_mode:
                        st.session_state.right_pane_mode = sw
                        st.rerun()
                if pane_mode == "word" and doc_md:
                    if st.button(
                        "Xóa Word",
                        icon=":material/delete_outline:",
                        key="word_btn_clear",
                        type="secondary",
                        help="Xóa tài liệu Word đang mở để mở tài liệu khác",
                    ):
                        st.session_state._last_deleted_word_doc = {
                            "title": doc_title,
                            "markdown": doc_md,
                        }
                        st.session_state.word_doc_markdown = ""
                        st.session_state.word_doc_title = ""
                        st.session_state.word_editor_text = ""
                        st.session_state.word_a4_rev = int(st.session_state.get("word_a4_rev", 0)) + 1
                        st.toast("Đã xóa tài liệu Word — sẵn sàng mở tài liệu mới.", icon=":material/delete_sweep:")
                        st.rerun()
                st.button(
                    "Thu gọn" if is_fs else "Toàn màn hình",
                    icon=":material/fullscreen_exit:" if is_fs else ":material/fullscreen:",
                    key="word_btn_fullscreen",
                    type="secondary",
                    on_click=_toggle_word_fullscreen,
                    help="Chuyển chế độ toàn màn hình cho khung phải",
                )
                st.button(
                    "",
                    icon=":material/close:",
                    key="word_btn_close",
                    type="tertiary",
                    on_click=_close_word_pane,
                    help="Đóng khung xem trước",
                )

        if pane_mode == "artifact":
            _render_artifact_panel(fullscreen=is_fs)
            return

        if not doc_md:
            st.info(
                "Chưa có tài liệu Word nào được mở. Hãy yêu cầu VTUS AI tạo file Word ở khung Chat, "
                "chọn nút **Mở trong Word** dưới bất kỳ câu trả lời nào, hoặc tải file `.docx` lên bên dưới.",
                icon=":material/info:",
            )

            with st.container(horizontal=True, vertical_alignment="center"):
                deleted_backup = st.session_state.get("_last_deleted_word_doc")
                if isinstance(deleted_backup, dict) and deleted_backup.get("markdown"):
                    if st.button(
                        "Hoàn tác xóa",
                        icon=":material/undo:",
                        key="word_btn_undo_delete",
                        type="secondary",
                    ):
                        _load_doc_into_word(
                            str(deleted_backup["markdown"]),
                            default_title=str(deleted_backup.get("title") or "Tài liệu VTUS AI"),
                            open_pane=True,
                        )
                        st.session_state._last_deleted_word_doc = None
                        st.rerun()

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
        if st.session_state.get("word_font_family") not in font_names:
            st.session_state.word_font_family = "Times New Roman"
        with font_cols[0]:
            picked_font = st.selectbox(
                "Font chữ (chuẩn .docx)",
                options=font_names,
                format_func=lambda f: WORD_FONT_OPTIONS[f]["label"],
                key="word_font_family",
            )
        if st.session_state.get("word_font_size") not in WORD_FONT_SIZES:
            st.session_state.word_font_size = 13
        with font_cols[1]:
            picked_size = st.selectbox(
                "Cỡ chữ (pt)",
                options=WORD_FONT_SIZES,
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
                use_omml=bool(st.session_state.get("word_use_omml", True)),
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
            with st.container(horizontal=True, vertical_alignment="center", gap="small"):
                st.checkbox("Header & trang", key="word_include_hf")
                st.checkbox(
                    "Công thức Word (OMML)",
                    key="word_use_omml",
                    help="Xuất công thức toán gốc sửa được trong Microsoft Word Equation Editor.",
                )
                with st.popover("Chèn ảnh", icon=":material/add_photo_alternate:"):
                    word_img_up = st.file_uploader(
                        "Chọn ảnh PNG/JPG/WEBP chèn vào tài liệu",
                        type=["png", "jpg", "jpeg", "webp"],
                        key="word_insert_img_up",
                    )
                    word_img_cap = st.text_input("Chú thích ảnh (tùy chọn)", key="word_insert_img_cap")
                    if word_img_up is not None and st.button("Chèn vào cuối tài liệu", type="primary", key="word_insert_img_btn"):
                        raw_img = bytes(word_img_up.getvalue() or b"")
                        if raw_img:
                            ext = Path(word_img_up.name).suffix.lower().lstrip(".")
                            mime = "image/png" if ext == "png" else ("image/webp" if ext == "webp" else "image/jpeg")
                            b64_img = base64.b64encode(raw_img).decode("ascii")
                            alt_clean = (word_img_cap.strip() or Path(word_img_up.name).stem).replace("[", "").replace("]", "")
                            img_md = f"\n\n![{alt_clean}](data:{mime};base64,{b64_img})\n"
                            st.session_state.word_doc_markdown = doc_md + img_md
                            st.session_state.word_editor_text = st.session_state.word_doc_markdown
                            st.session_state.word_a4_rev = int(st.session_state.get("word_a4_rev", 0)) + 1
                            st.rerun()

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
