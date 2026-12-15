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
        if is_word_request:
            record["is_word"] = True
            st.session_state.word_preview = {
                "content": reply,
                "title": "Bản xem trước Word",
                "file_name": "VTUS_AI_Document.docx",
            }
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

if "word_preview" not in st.session_state:
    st.session_state.word_preview = None

if "flash_notes" not in st.session_state:
    st.session_state.flash_notes = []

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
