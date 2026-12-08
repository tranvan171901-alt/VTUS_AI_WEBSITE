import base64
from datetime import datetime
import inspect
import json
from pathlib import Path
import random
import uuid

import streamlit as st
import streamlit.components.v1 as components

from modules import brain, storage

# --- Thành phần tùy chọn: bộ đọc tài liệu & module tìm kiếm web -------------
try:
    from modules.doc_reader import extract_text_from_uploaded_file
    HAS_DOC_READER = True
except Exception:
    extract_text_from_uploaded_file = None  # type: ignore[assignment]
    HAS_DOC_READER = False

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
IMAGES_DIR = DATA_DIR / "images"
PASTE_DIR = DATA_DIR / "_paste_component"
SESSIONS_DIR.mkdir(parents=True, exist_ok=True)
IMAGES_DIR.mkdir(parents=True, exist_ok=True)
PASTE_DIR.mkdir(parents=True, exist_ok=True)

IMAGE_EXTENSIONS = (".png", ".jpg", ".jpeg", ".webp")
ALLOWED_UPLOAD_TYPES = ["png", "jpg", "jpeg", "webp", "pdf", "docx", "csv", "xlsx", "txt"]
HISTORY_LIMIT = 6          # số tin nhắn lịch sử gửi kèm mỗi lượt
MAX_PASTED_IMAGES = 4      # số ảnh dán tối đa cho một tin nhắn
DEFAULT_IMAGE_REQUEST = "Hãy phân tích và mô tả chi tiết tệp/hình ảnh này."

ALL_SUGGESTIONS = [
    "Đố vui trắc nghiệm 5 câu hại não, hết câu mới lộ đáp án",
    "Kể một câu chuyện ngắn plot twist cực gắt, đọc cuốn tới phút cuối",
    "Tạo một tình huống giả tưởng 'nếu bạn có siêu năng lực...' và cho tôi lựa chọn",
    "Gợi ý vài bộ phim, game hoặc nhạc chill hợp tâm trạng đang chán",
    "Chơi trò đoán từ hoặc giải câu đố suy luận logic với tôi nhé",
    "Viết một đoạn đối thoại ngắn vui nhộn giữa hai người bạn lâu ngày mới gặp",
    "Hôm nay tâm trạng hơi lửng lơ, nói chuyện phiếm với tôi cho đỡ chán đi",
    "Phân tích giúp mình một góc nhìn thú vị về thói quen trì hoãn",
    "Nếu phải chọn chỉ 3 thứ mang theo khi đi xa dài ngày, bạn sẽ chọn gì và vì sao?",
    "Đặt cho mình vài câu hỏi sâu một chút để tự nhìn lại bản thân cuối năm",
    "Gợi ý vài cách kiếm thêm thu nhập nhỏ, thực tế mà không cần vốn lớn",
    "Lên thực đơn ăn uống nhanh gọn, ngon miệng cho mấy ngày lười nấu nướng",
    "Tóm tắt nhanh những xu hướng công nghệ và AI đáng chú ý hiện nay",
    "Gợi ý cách sắp xếp lại bàn làm việc hoặc lịch trình ngày cho đỡ rối",
    "Giải thích một khái niệm khó theo kiểu ví dụ đời thường, dễ nhớ nhất",
    "Giúp mình rà lại code hoặc ý tưởng dự án cho gọn, mượt và ít lỗi hơn",
]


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
    """Gọi widget ở chế độ rộng hết cỡ, tự chọn tham số đúng theo phiên bản."""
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


# ----------------------------------------------------------------------
# Component dán ảnh (Ctrl+V). components.html KHÔNG trả dữ liệu về Python được,
# nên dùng component hai chiều tối giản (giao thức postMessage của Streamlit).
# Ảnh được thu nhỏ ngay ở trình duyệt (tối đa 1600px, JPEG) cho nhẹ.
# ----------------------------------------------------------------------
_PASTE_HTML = """<!doctype html>
<html><body style="margin:0"><script>
(function () {
  function post(msg) {
    window.parent.postMessage(Object.assign({ isStreamlitMessage: true }, msg), "*");
  }
  function setValue(v) {
    post({ type: "streamlit:setComponentValue", value: v, dataType: "json" });
  }
  post({ type: "streamlit:componentReady", apiVersion: 1 });
  post({ type: "streamlit:setFrameHeight", height: 0 });

  var MAX = 1600;
  function shrink(file, done) {
    var reader = new FileReader();
    reader.onload = function () {
      var img = new Image();
      img.onload = function () {
        var scale = Math.min(1, MAX / Math.max(img.width, img.height));
        var w = Math.max(1, Math.round(img.width * scale));
        var h = Math.max(1, Math.round(img.height * scale));
        var c = document.createElement("canvas");
        c.width = w; c.height = h;
        var ctx = c.getContext("2d");
        ctx.fillStyle = "#ffffff";
        ctx.fillRect(0, 0, w, h);
        ctx.drawImage(img, 0, 0, w, h);
        done(c.toDataURL("image/jpeg", 0.85));
      };
      img.onerror = function () { done(reader.result); };
      img.src = reader.result;
    };
    reader.readAsDataURL(file);
  }

  var doc;
  try { doc = window.parent.document; } catch (e) { return; }
  if (doc.__vtusPaste) { doc.removeEventListener("paste", doc.__vtusPaste); }
  doc.__vtusPaste = function (e) {
    var items = (e.clipboardData && e.clipboardData.items) || [];
    for (var i = 0; i < items.length; i++) {
      var it = items[i];
      if (it.type && it.type.indexOf("image/") === 0) {
        var file = it.getAsFile();
        if (!file) { continue; }
        shrink(file, function (url) { setValue({ url: url, ts: Date.now() }); });
        break;
      }
    }
  };
  doc.addEventListener("paste", doc.__vtusPaste);
})();
</script></body></html>
"""


def _init_paste_component():
    index_path = PASTE_DIR / "index.html"
    try:
        if not index_path.exists() or index_path.read_text(encoding="utf-8") != _PASTE_HTML:
            index_path.write_text(_PASTE_HTML, encoding="utf-8")
        return components.declare_component("vtus_paste", path=str(PASTE_DIR))
    except Exception:
        return None


_paste_component = _init_paste_component()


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
    safe_id = "".join(ch for ch in session_id if ch.isalnum() or ch in ("-", "_"))
    return SESSIONS_DIR / f"{safe_id}.json"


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
    """Khi mở tab mới: dùng lại phiên trống sẵn có (không tạo trùng), hoặc tạo mới nếu chưa có."""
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
    if path.exists():
        path.unlink()


def _make_session_title(first_user_msg: str) -> str:
    cleaned = " ".join((first_user_msg or "").strip().split())
    if not cleaned:
        return "Cuộc trò chuyện mới"
    return cleaned[:34] + ("..." if len(cleaned) > 34 else "")


def _history_before_last_user(messages: list[dict]) -> list[dict]:
    """Lịch sử gửi cho model = các tin nhắn đứng trước tin nhắn user cuối cùng."""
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
# Tìm kiếm web (dùng chung quy tắc với brain.py, không tìm lặp hai lần)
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
    mode = str(getattr(brain, "WEB_SEARCH_MODE", "auto"))
    if mode == "off":
        return False
    if mode == "always":
        return True
    needs = getattr(brain, "needs_web", None)
    return bool(needs(cleaned)) if callable(needs) else True


def _run_web_search(query: str) -> tuple[str, str]:
    try:
        raw = ""
        if web_search is not None:
            fn = getattr(web_search, "search", None) or getattr(web_search, "search_web", None)
            if callable(fn):
                raw = str(fn(query) or "").strip()
        if not raw:
            brain_fn = getattr(brain, "web_search", None)
            if callable(brain_fn):
                raw = str(brain_fn(query) or "").strip()
        if raw:
            return raw, "Đã lấy dữ liệu từ Internet"
        return "", "Không có dữ liệu mới từ Internet, trả lời bằng kiến thức có sẵn"
    except Exception as exc:
        return "", f"Không thể tra cứu Internet ({type(exc).__name__}), trả lời bằng kiến thức có sẵn"


# ----------------------------------------------------------------------
# Lưu ảnh
# ----------------------------------------------------------------------
def _ext_from_mime(mime: str) -> str:
    m = (mime or "").lower()
    if "png" in m:
        return ".png"
    if "webp" in m:
        return ".webp"
    if "gif" in m:
        return ".gif"
    return ".jpg"


def _save_raw_bytes_to_disk(raw: bytes, mime: str = "image/png") -> str | None:
    if not raw:
        return None
    ext = _ext_from_mime(mime)
    filename = f"{datetime.now().strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:8]}{ext}"
    file_path = IMAGES_DIR / filename
    file_path.write_bytes(raw)
    return str(file_path.relative_to(BASE_DIR)).replace("\\", "/")


def _save_data_url_to_disk(data_url: str) -> str | None:
    if not data_url or not isinstance(data_url, str):
        return None
    if data_url.startswith("data:") and ";base64," in data_url:
        header, b64_part = data_url.split(";base64,", 1)
        mime = header.removeprefix("data:").strip() or "image/png"
        try:
            raw = base64.b64decode(b64_part.strip())
            return _save_raw_bytes_to_disk(raw, mime=mime)
        except Exception:
            return None
    return data_url


def _save_uploaded_file_to_disk(uploaded_file) -> str | None:
    try:
        raw = bytes(uploaded_file.getvalue())
        if not raw:
            return None
        mime = getattr(uploaded_file, "type", None) or "image/png"
        return _save_raw_bytes_to_disk(raw, mime=mime)
    except Exception:
        return None


def _resolve_image_source(img_item) -> str | None:
    if isinstance(img_item, dict):
        rel = img_item.get("path") or img_item.get("url")
        img_item = rel
    if not isinstance(img_item, str) or not img_item.strip():
        return None
    s = img_item.strip()
    if s.startswith("data:") or s.startswith("http://") or s.startswith("https://"):
        return s
    p = Path(s)
    if not p.is_absolute():
        p = BASE_DIR / p
    if p.is_file():
        return str(p)
    return None


def _is_image_file(file_obj) -> bool:
    name = (getattr(file_obj, "name", "") or "").lower()
    mime = (getattr(file_obj, "type", "") or "").lower()
    return name.endswith(IMAGE_EXTENSIONS) or mime.startswith("image/")


# ----------------------------------------------------------------------
# Chuẩn bị model + prompt (tài liệu đi qua brain.build_enriched_prompt để
# được cắt gọn theo MAX_DOC_CHARS và hỗ trợ nhiều tệp)
# ----------------------------------------------------------------------
def _prepare_model_and_prompt(
    selected_model: str,
    user_prompt: str,
    has_image: bool,
    doc_files: list | None = None,
) -> tuple[str, bool, str, str | None]:
    active_model = selected_model
    switched_vision = False
    if hasattr(brain, "route_model"):
        active_model, switched_vision = brain.route_model(selected_model, has_image)

    clean_q = (user_prompt or "").strip() or "Hãy phân tích nội dung tệp được đính kèm."
    docs = [f for f in (doc_files or []) if f is not None]
    if not docs:
        return active_model, switched_vision, clean_q, None

    if hasattr(brain, "build_enriched_prompt"):
        enriched_prompt, file_status = brain.build_enriched_prompt(clean_q, docs)
        return active_model, switched_vision, enriched_prompt, file_status

    first = docs[0]
    if HAS_DOC_READER and extract_text_from_uploaded_file is not None:
        try:
            doc_res = extract_text_from_uploaded_file(first)
        except Exception as exc:
            doc_res = {"ok": False, "error": f"Không đọc được tài liệu ({type(exc).__name__})."}
        if doc_res.get("ok"):
            enriched = (
                "Dưới đây là nội dung trích xuất từ tài liệu cục bộ. "
                "Hãy trả lời người dùng dựa trên nội dung này:\n\n"
                f"=== TÀI LIỆU: {first.name} ===\n"
                f"{doc_res.get('text', '')}\n\n"
                f"=== YÊU CẦU ===\n"
                f"{clean_q}"
            )
            return active_model, switched_vision, enriched, f"Đã đọc tài liệu: {first.name}"
        err_msg = doc_res.get("error") or "Không thể đọc nội dung tài liệu."
        return active_model, switched_vision, f"{clean_q}\n\n[Lưu ý hệ thống: {err_msg}]", err_msg

    return active_model, switched_vision, clean_q, f"Đã đính kèm tệp: {first.name}"


def _render_message_content(msg: dict) -> None:
    content = msg.get("content") or ""
    if content:
        st.markdown(content)
    msg_images = msg.get("images") or []
    for img in msg_images:
        src = _resolve_image_source(img)
        if src:
            st.image(src, width=280)


def _call_brain_stream(
    prompt: str,
    history: list[dict],
    model_name: str,
    system_instruction: str,
    images: list,
    temperature: float,
):
    sig = inspect.signature(brain.stream_reply)
    kwargs = {
        "prompt": prompt,
        "history": history,
        "model_name": model_name,
        "system_instruction": system_instruction,
    }
    if "images" in sig.parameters:
        kwargs["images"] = images
    if "temperature" in sig.parameters:
        kwargs["temperature"] = temperature
    return brain.stream_reply(**kwargs)


def _call_brain_generate(
    prompt: str,
    history: list[dict],
    model_name: str,
    system_instruction: str,
    images: list,
    temperature: float,
) -> str:
    sig = inspect.signature(brain.generate_reply)
    kwargs = {
        "prompt": prompt,
        "history": history,
        "model_name": model_name,
        "system_instruction": system_instruction,
    }
    if "images" in sig.parameters:
        kwargs["images"] = images
    if "temperature" in sig.parameters:
        kwargs["temperature"] = temperature
    return brain.generate_reply(**kwargs)


def _tee_stream(stream, sink: list):
    """Vừa stream ra màn hình vừa giữ lại phần đã nhận (để cứu phản hồi bị ngắt giữa chừng)."""
    for chunk in stream:
        sink.append(chunk)
        yield chunk


def _run_assistant_turn(
    session: dict,
    effective_prompt: str,
    raw_user_query: str,
    images_for_brain: list,
    selected_model: str,
    long_term_memory: str,
    history_slice: list[dict],
) -> None:
    search_context = ""
    if raw_user_query and _should_auto_search_web(raw_user_query):
        with st.status("Đang tra cứu Internet...", expanded=False) as status_box:
            search_context, status_msg = _run_web_search(raw_user_query)
            status_box.update(label=status_msg, state="complete", expanded=False)

    system_prompt = brain.build_system_instruction(
        long_term_memory=long_term_memory,
        search_context=search_context,
    )
    temperature = float(st.session_state.get("temperature", 0.7))

    reply = ""
    error_text: str | None = None
    collected: list[str] = []
    with st.chat_message("assistant"):
        try:
            if hasattr(brain, "stream_reply"):
                streamed = st.write_stream(
                    _tee_stream(
                        _call_brain_stream(
                            prompt=effective_prompt,
                            history=history_slice,
                            model_name=selected_model,
                            system_instruction=system_prompt,
                            images=images_for_brain,
                            temperature=temperature,
                        ),
                        collected,
                    )
                )
                reply = (streamed if isinstance(streamed, str) else "".join(collected)).strip()
                if not reply:
                    error_text = "Mô hình chưa trả về nội dung."
                    st.markdown(error_text)
            else:
                with st.spinner("Đang suy nghĩ..."):
                    reply = _call_brain_generate(
                        prompt=effective_prompt,
                        history=history_slice,
                        model_name=selected_model,
                        system_instruction=system_prompt,
                        images=images_for_brain,
                        temperature=temperature,
                    ).strip()
                if reply:
                    st.markdown(reply)
                else:
                    error_text = "Mô hình chưa trả về nội dung."
                    st.markdown(error_text)
        except Exception as exc:
            partial = "".join(collected).strip()
            if partial:  # giữ lại phần đã nhận được thay vì mất sạch
                reply = partial
                note = f"Phản hồi bị ngắt giữa chừng: {exc}"
                st.warning(note)
                st.session_state.flash_notes.append(f"⚠️ {note}")
            else:
                error_text = f"Đã xảy ra lỗi khi gọi mô hình: {exc}"
                st.markdown(error_text)

    if error_text is None and reply and not _is_error_message(reply):
        session["messages"].append({"role": "assistant", "content": reply})
        session["updated_at"] = datetime.now().isoformat(timespec="seconds")
        _save_session_record(session)
    else:
        st.session_state.last_failed_prompt = effective_prompt
        st.session_state.last_error = error_text or reply or "Không nhận được phản hồi."


# ----------------------------------------------------------------------
# Khởi tạo state
# ----------------------------------------------------------------------
if "sessions" not in st.session_state or "active_session_id" not in st.session_state:
    loaded_sessions = _load_all_sessions()
    st.session_state.sessions, st.session_state.active_session_id = _ensure_startup_empty_session(
        loaded_sessions
    )

if "long_term_memory" not in st.session_state:
    mem = storage.load_memory() if hasattr(storage, "load_memory") else ""
    st.session_state.long_term_memory = str(mem or "").strip()

if "pending_prompt" not in st.session_state:
    st.session_state.pending_prompt = None

if "pasted_images" not in st.session_state:
    st.session_state.pasted_images = []

if "last_paste_ts" not in st.session_state:
    st.session_state.last_paste_ts = None

if "visible_suggestions" not in st.session_state:
    st.session_state.visible_suggestions = _pick_suggestions(4)

if "last_failed_prompt" not in st.session_state:
    st.session_state.last_failed_prompt = None

if "last_error" not in st.session_state:
    st.session_state.last_error = None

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

    model_options = getattr(
        brain,
        "MODEL_OPTIONS",
        {"Gemini (Flash)": "gemini:gemini-3.8-flash"},
    )
    selected_label = st.selectbox(
        "Chọn mô hình AI",
        options=list(model_options.keys()),
        index=0,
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
        st.session_state.pasted_images = []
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
# Khu vực chat
# ----------------------------------------------------------------------
st.header(current_session["title"] if current_session["messages"] else "VTUS AI")

for msg in current_session["messages"]:
    with st.chat_message(msg["role"]):
        _render_message_content(msg)

# ghi chú của lượt trước (chuyển vision, đã đọc tệp, cảnh báo...)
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
            retry_images = []
            for m in reversed(msgs):
                if m.get("role") == "user":
                    for img_rel in (m.get("images") or []):
                        src = _resolve_image_source(img_rel)
                        if src:
                            retry_images.append(src)
                    break
            retry_model = selected_model
            if hasattr(brain, "route_model"):
                retry_model, _ = brain.route_model(selected_model, bool(retry_images))
            st.session_state.last_failed_prompt = None
            st.session_state.last_error = None
            _run_assistant_turn(
                session=current_session,
                effective_prompt=retry_prompt,
                raw_user_query=retry_prompt,
                images_for_brain=retry_images,
                selected_model=retry_model,
                long_term_memory=st.session_state.long_term_memory,
                history_slice=_history_before_last_user(current_session["messages"]),
            )
            st.rerun()

if not current_session["messages"]:
    head_col, refresh_col = st.columns([0.78, 0.22])
    with head_col:
        st.caption("Bắt đầu trò chuyện hoặc chọn một gợi ý tự nhiên bên dưới:")
    with refresh_col:
        if _wide(st.button, "🔄 Đổi gợi ý", key="refresh_suggestions"):
            st.session_state.visible_suggestions = _pick_suggestions(
                4, exclude=st.session_state.visible_suggestions
            )
            st.rerun()

    cols = st.columns(2)
    for idx, suggestion in enumerate(st.session_state.visible_suggestions):
        with cols[idx % 2]:
            if _wide(st.button, suggestion, key=f"quick_{idx}_{suggestion[:12]}"):
                st.session_state.pending_prompt = suggestion
                st.rerun()

# --- Dán ảnh (Ctrl+V) --------------------------------------------------
pasted_payload = _paste_component(key="vtus_paste", default=None) if _paste_component else None

if isinstance(pasted_payload, dict) and pasted_payload.get("url"):
    paste_ts = pasted_payload.get("ts")
    # chỉ nhận mỗi lần dán MỘT lần (giá trị component được giữ lại qua các lần rerun)
    if paste_ts != st.session_state.last_paste_ts:
        st.session_state.last_paste_ts = paste_ts
        if len(st.session_state.pasted_images) < MAX_PASTED_IMAGES:
            st.session_state.pasted_images.append({"url": pasted_payload["url"], "ts": paste_ts})

if st.session_state.pasted_images:
    st.caption("Ảnh đã dán (sẽ gửi kèm tin nhắn tiếp theo):")
    prev_cols = st.columns(min(len(st.session_state.pasted_images), 4))
    for i, item in enumerate(st.session_state.pasted_images):
        with prev_cols[i % len(prev_cols)]:
            _wide(st.image, item["url"])
    act_a, act_b, _ = st.columns([0.3, 0.3, 0.4])
    with act_a:
        if _wide(st.button, "Phân tích ngay", key="analyze_pasted_images"):
            st.session_state.pending_prompt = DEFAULT_IMAGE_REQUEST
            st.rerun()
    with act_b:
        if _wide(st.button, "Xóa ảnh đã dán", key="clear_pasted_images"):
            st.session_state.pasted_images = []
            st.rerun()

# --- Ô nhập chat -------------------------------------------------------
chat_sig = inspect.signature(st.chat_input)
if "accept_file" in chat_sig.parameters:
    raw_chat_input = st.chat_input(
        "Nhập câu hỏi hoặc đính kèm ảnh/tài liệu cho VTUS AI...",
        accept_file="multiple",
        file_type=ALLOWED_UPLOAD_TYPES,
    )
else:
    raw_chat_input = st.chat_input("Nhập câu hỏi cho VTUS AI...")

typed_prompt = ""
attached_files: list = []
if raw_chat_input is not None:
    if hasattr(raw_chat_input, "text"):
        typed_prompt = (raw_chat_input.text or "").strip()
        attached_files = list(getattr(raw_chat_input, "files", None) or [])
    else:
        typed_prompt = str(raw_chat_input).strip()

user_prompt = typed_prompt or (st.session_state.pending_prompt or "")
if st.session_state.pending_prompt and typed_prompt:
    st.session_state.pending_prompt = None

attached_images = [f for f in attached_files if _is_image_file(f)]
attached_docs = [f for f in attached_files if not _is_image_file(f)]

# CHỈ gửi khi người dùng thật sự gửi (nhập chữ / chọn gợi ý / đính kèm tệp).
# Dán ảnh một mình không tự gửi.
if user_prompt or attached_files:
    st.session_state.pending_prompt = None
    st.session_state.last_failed_prompt = None
    st.session_state.last_error = None

    pasted_now = list(st.session_state.pasted_images)
    images_for_brain = pasted_now + attached_images
    has_image = bool(images_for_brain)

    saved_image_paths: list[str] = []
    for item in pasted_now:
        if isinstance(item, dict) and item.get("url"):
            saved_rel = _save_data_url_to_disk(item["url"])
            if saved_rel:
                saved_image_paths.append(saved_rel)
    for up_img in attached_images:
        saved_rel = _save_uploaded_file_to_disk(up_img)
        if saved_rel:
            saved_image_paths.append(saved_rel)

    base_query = user_prompt or DEFAULT_IMAGE_REQUEST
    if attached_docs and not user_prompt:
        names = ", ".join(f"'{d.name}'" for d in attached_docs)
        base_query = f"Hãy tóm tắt và phân tích tài liệu {names}."

    active_model, switched_vision, effective_prompt, file_status = _prepare_model_and_prompt(
        selected_model=selected_model,
        user_prompt=base_query,
        has_image=has_image,
        doc_files=attached_docs,
    )

    if switched_vision:
        st.session_state.flash_notes.append(
            f"⚡ Tự động chuyển sang luồng Vision ({active_model}) để phân tích ảnh."
        )
    if file_status:
        st.session_state.flash_notes.append(f"📎 {file_status}")

    display_text = base_query
    missing_names = [d.name for d in attached_docs if d.name not in display_text]
    if missing_names:
        listed = ", ".join(f"`{n}`" for n in missing_names)
        display_text = f"{display_text}\n\n📎 Tệp đính kèm: {listed}"

    if not current_session["messages"]:
        current_session["title"] = _make_session_title(display_text)

    user_msg_record: dict = {"role": "user", "content": display_text}
    if saved_image_paths:
        user_msg_record["images"] = saved_image_paths

    current_session["messages"].append(user_msg_record)
    current_session["updated_at"] = datetime.now().isoformat(timespec="seconds")
    _save_session_record(current_session)

    with st.chat_message("user"):
        _render_message_content(user_msg_record)

    st.session_state.pasted_images = []

    _run_assistant_turn(
        session=current_session,
        effective_prompt=effective_prompt,
        raw_user_query=user_prompt,
        images_for_brain=images_for_brain,
        selected_model=active_model,
        long_term_memory=st.session_state.long_term_memory,
        history_slice=_history_before_last_user(current_session["messages"]),
    )
    st.rerun()  # cập nhật tiêu đề/số tin nhắn ở sidebar và hiện lỗi (nếu có) cùng nút "Thử lại"