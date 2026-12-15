from __future__ import annotations

import html
import os
from pathlib import Path
import re
from typing import Any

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

APP_TITLE = "VTUS AI"
APP_SUBTITLE = "Trợ lý AI đa mô hình & Xem trước tài liệu A4"

st.set_page_config(
    page_title=APP_TITLE,
    page_icon="📄",
    layout="wide",
    initial_sidebar_state="expanded",
)


def _get_secret(key: str, default: str = "") -> str:
    val = (os.getenv(key) or "").strip()
    if val:
        return val
    try:
        if hasattr(st, "secrets") and key in st.secrets:
            return str(st.secrets[key]).strip()
    except Exception:  # noqa: BLE001
        pass
    return default


def _init_session_state() -> None:
    if "messages" not in st.session_state:
        st.session_state.messages = []
    if "selected_model" not in st.session_state:
        st.session_state.selected_model = brain.DEFAULT_MODEL
    if "temperature" not in st.session_state:
        st.session_state.temperature = 0.7
    if "use_grounding" not in st.session_state:
        st.session_state.use_grounding = False
    if "long_term_memory" not in st.session_state:
        st.session_state.long_term_memory = storage.load_memory("default")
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
    if "show_doc_sidebar" not in st.session_state:
        st.session_state.show_doc_sidebar = True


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
    st.session_state.show_doc_sidebar = True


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


def _render_a4_preview_sidebar() -> None:
    with st.sidebar:
        st.markdown("## 📄 Xem trước tài liệu (A4)")
        st.toggle("Hiển thị khung xem trước A4", key="show_doc_sidebar")

        docx_bytes: bytes = st.session_state.get("active_doc_docx") or b""
        doc_md: str = st.session_state.get("active_doc_md") or ""
        doc_title: str = st.session_state.get("active_doc_title") or "Tai_lieu_VTUS_AI"

        if not st.session_state.show_doc_sidebar:
            st.caption("Khung xem trước A4 đang tạm ẩn.")
            return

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

        c_zoom1, c_zoom2, c_zoom3 = st.columns([1, 1, 1.4])
        with c_zoom1:
            if st.button("➖", help="Thu nhỏ", use_container_width=True, key="btn_zoom_out"):
                st.session_state.preview_zoom = max(70, int(st.session_state.preview_zoom) - 10)
                st.rerun()
        with c_zoom2:
            if st.button("➕", help="Phóng to", use_container_width=True, key="btn_zoom_in"):
                st.session_state.preview_zoom = min(140, int(st.session_state.preview_zoom) + 10)
                st.rerun()
        with c_zoom3:
            st.markdown(
                f"<div style='text-align:center;padding-top:6px;font-weight:600;'>{st.session_state.preview_zoom}%</div>",
                unsafe_allow_html=True,
            )

        preview_info = docx_bytes_to_preview_html(docx_bytes)
        pages = _split_pages_html(str(preview_info.get("html") or ""))
        total_pages = max(1, len(pages))
        current_page = max(1, min(int(st.session_state.preview_page), total_pages))
        st.session_state.preview_page = current_page

        p_prev, p_info, p_next = st.columns([1, 1.5, 1])
        with p_prev:
            if st.button("◀", disabled=(current_page <= 1), use_container_width=True, key="btn_prev_page"):
                st.session_state.preview_page = current_page - 1
                st.rerun()
        with p_info:
            st.markdown(
                f"<div style='text-align:center;padding-top:6px;'>Trang {current_page}/{total_pages}</div>",
                unsafe_allow_html=True,
            )
        with p_next:
            if st.button("▶", disabled=(current_page >= total_pages), use_container_width=True, key="btn_next_page"):
                st.session_state.preview_page = current_page + 1
                st.rerun()

        st.download_button(
            label="⬇️ Tải file Word (.docx)",
            data=docx_bytes,
            file_name=make_docx_filename(doc_title),
            mime="application/vnd.openxmlformats-officedocument.wordprocessingml.document",
            use_container_width=True,
        )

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
            <style>
            .vtus-a4-scroll {{
                max-height: 540px;
                overflow: auto;
                background: #1e293b;
                padding: 12px 8px;
                border-radius: 8px;
            }}
            .vtus-a4-sheet {{
                width: {a4_width_px}px;
                max-width: 100%;
                min-height: {a4_min_height_px}px;
                margin: 0 auto;
                background: #ffffff;
                color: #111827;
                font-family: "Times New Roman", Times, serif;
                font-size: {font_pt}pt;
                line-height: 1.35;
                padding: {pad_top}px {pad_right}px {pad_bottom}px {pad_left}px;
                box-shadow: 0 4px 16px rgba(0,0,0,0.28);
                border-radius: 2px;
                box-sizing: border-box;
            }}
            .vtus-a4-sheet h1 {{ font-size: 1.35em; text-align: center; margin: 0 0 10px 0; color: #0f172a; }}
            .vtus-a4-sheet h2 {{ font-size: 1.18em; margin: 12px 0 6px 0; color: #1e3a8a; }}
            .vtus-a4-sheet h3 {{ font-size: 1.08em; margin: 10px 0 4px 0; color: #1e293b; }}
            .vtus-a4-sheet p {{ margin: 0 0 8px 0; }}
            .vtus-a4-sheet table {{ width: 100%; border-collapse: collapse; margin: 8px 0 12px 0; font-size: 0.92em; }}
            .vtus-a4-sheet th, .vtus-a4-sheet td {{ border: 1px solid #94a3b8; padding: 5px 7px; text-align: left; }}
            .vtus-a4-sheet th {{ background: #e2e8f0; font-weight: bold; }}
            </style>
            <div class="vtus-a4-scroll">
                <div class="vtus-a4-sheet">
                    {page_html}
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        with st.expander("Bộ nhớ dài hạn & Cài đặt mô hình", expanded=False):
            model_labels = list(brain.MODEL_OPTIONS.keys())
            current_label = next(
                (k for k, v in brain.MODEL_OPTIONS.items() if v == st.session_state.selected_model),
                model_labels[0],
            )
            chosen_label = st.selectbox("Mô hình AI", model_labels, index=model_labels.index(current_label))
            st.session_state.selected_model = brain.MODEL_OPTIONS[chosen_label]

            st.session_state.temperature = st.slider(
                "Độ sáng tạo (Temperature)",
                min_value=0.0,
                max_value=1.2,
                value=float(st.session_state.temperature),
                step=0.1,
            )
            st.session_state.use_grounding = st.checkbox(
                "Tìm kiếm web (Grounding / Tavily)",
                value=bool(st.session_state.use_grounding),
            )

            mem_val = st.text_area(
                "Ghi nhớ dài hạn",
                value=st.session_state.long_term_memory,
                height=110,
            )
            if st.button("Lưu ghi nhớ", use_container_width=True):
                st.session_state.long_term_memory = storage.save_memory(mem_val, "default")
                st.success("Đã lưu ghi nhớ.")


def _render_chat_history() -> None:
    for msg in st.session_state.messages:
        role = msg.get("role") or "user"
        content = msg.get("content") or ""
        with st.chat_message(role):
            st.markdown(content)


def main() -> None:
    _init_session_state()
    _render_a4_preview_sidebar()

    col_title, col_action = st.columns([5, 1.5])
    with col_title:
        st.title(APP_TITLE)
        st.caption(APP_SUBTITLE)
    with col_action:
        if st.session_state.active_doc_docx:
            st.download_button(
                label="Tải .DOCX",
                data=st.session_state.active_doc_docx,
                file_name=make_docx_filename(st.session_state.active_doc_title or "Tai_lieu_VTUS_AI"),
                mime="application/vnd.openxmlformats-officedocument.wordprocessingml.document",
                use_container_width=True,
                key="top_download_docx",
            )
        if st.button("Cuộc trò chuyện mới", use_container_width=True, key="btn_new_chat"):
            st.session_state.messages = []
            st.rerun()

    _render_chat_history()

    uploaded = st.file_uploader(
        "Đính kèm tài liệu hoặc ảnh (PDF, DOCX, TXT, CSV, XLSX, PNG, JPG)",
        type=["pdf", "docx", "doc", "txt", "md", "csv", "xlsx", "png", "jpg", "jpeg", "webp"],
        accept_multiple_files=False,
        key="chat_file_uploader",
    )

    user_prompt = st.chat_input("Nhập câu hỏi hoặc yêu cầu tạo/chỉnh sửa tài liệu Word...")
    if not user_prompt:
        return

    has_active_doc = bool(st.session_state.active_doc_md)
    wants_doc = wants_word_file(user_prompt, has_active_doc=has_active_doc)
    is_edit_doc = has_active_doc and is_word_edit_request(user_prompt)

    enriched_prompt, status_note, media_parts = brain.build_enriched_prompt(
        user_prompt=user_prompt,
        uploaded_file=uploaded,
    )

    display_user_msg = user_prompt + (f"\n\n*{status_note}*" if status_note else "")
    st.session_state.messages.append({"role": "user", "content": display_user_msg})
    with st.chat_message("user"):
        st.markdown(display_user_msg)

    base_instr = ""
    if is_edit_doc and st.session_state.active_doc_md:
        base_instr = (
            "Bạn đang chỉnh sửa tài liệu hiện có dưới đây. Hãy trả về toàn bộ tài liệu đã cập nhật hoàn chỉnh "
            "bằng Markdown chuẩn (có tiêu đề #, ##, bảng nếu cần), không cắt bớt:\n\n"
            f"{st.session_state.active_doc_md[:12000]}"
        )
    elif wants_doc:
        base_instr = (
            "Hãy trình bày nội dung dưới dạng tài liệu hoàn chỉnh, rõ ràng bằng Markdown chuẩn "
            "(có tiêu đề #, ##, danh sách hoặc bảng biểu phù hợp để xuất ra Word chuẩn A4)."
        )

    sys_prompt = brain.build_system_instruction(
        base_instruction=base_instr,
        long_term_memory=st.session_state.long_term_memory,
    )

    history_for_llm: list[dict[str, Any]] = [
        {"role": m["role"], "content": m["content"]}
        for m in st.session_state.messages[:-1]
        if isinstance(m, dict) and m.get("role") in ("user", "assistant") and m.get("content")
    ]

    with st.chat_message("assistant"):
        placeholder = st.empty()
        full_reply = ""
        for chunk in brain.stream_reply(
            prompt=enriched_prompt,
            history=history_for_llm,
            model_name=st.session_state.selected_model,
            system_instruction=sys_prompt,
            temperature=float(st.session_state.temperature),
            media_parts=media_parts,
            use_grounding=bool(st.session_state.use_grounding),
        ):
            full_reply += chunk
            placeholder.markdown(full_reply + " ▌")
        placeholder.markdown(full_reply)

    st.session_state.messages.append({"role": "assistant", "content": full_reply})

    if (wants_doc or is_edit_doc) and full_reply.strip():
        _set_active_document(full_reply)
        st.rerun()


if __name__ == "__main__":
    main()
