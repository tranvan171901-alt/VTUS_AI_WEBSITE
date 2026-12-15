def _render_message_content(msg: dict, msg_key: str = "") -> None:
    if msg.get("web_note"):
        st.caption(f"🌐 {msg['web_note']}")
    content = msg.get("content") or ""
    is_word_msg = bool(msg.get("role") == "assistant" and msg.get("is_word") and content.strip())

    if content and not is_word_msg:
        st.markdown(content)

    if is_word_msg:
        docx_bytes = markdown_to_docx_bytes(content)
        lines = [ln.strip("#").strip() for ln in content.splitlines() if ln.strip()]
        doc_title = (lines[0] if lines else "Tài liệu Word")[:70]

        with st.container(border=True):
            col_title, col_dl = st.columns([0.68, 0.32], vertical_alignment="center")
            with col_title:
                st.markdown(f"📄 **Bản xem trước Word:** {doc_title}")
            with col_dl:
                st.download_button(
                    label="📥 Tải .docx",
                    data=docx_bytes,
                    file_name="VTUS_AI_Document.docx",
                    mime="application/vnd.openxmlformats-officedocument.wordprocessingml.document",
                    key=f"dl_word_{msg_key or abs(hash(content))}",
                    type="primary",
                )
            st.divider()
            with st.expander("👁️ Xem nội dung tài liệu Word", expanded=True):
                st.markdown(content)

    if msg.get("role") == "assistant":
        total = msg.get("elapsed")
        first = msg.get("first_token")
        if isinstance(total, (int, float)):
            if isinstance(first, (int, float)):
                st.caption(f"⏱️ Bắt đầu trả lời sau {first:.1f}s · hoàn tất sau {total:.1f}s")
            else:
                st.caption(f"⏱️ Hoàn tất sau {total:.1f}s")
