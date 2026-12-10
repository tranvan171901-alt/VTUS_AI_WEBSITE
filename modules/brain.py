from __future__ import annotations

# modules/brain.py
# ------------------------------------------------------------
# Gọi các mô hình AI đám mây (Groq, Gemini, NVIDIA NIM, OpenRouter) để trả lời câu hỏi
# - CHỈ xử lý văn bản (đã BỎ phần đọc hình ảnh); đọc Word/PDF/CSV/XLSX/TXT vẫn giữ
# - Hỗ trợ streaming (Iterator[str]) và trả về chuỗi đầy đủ (str)
# - Ghép system prompt, lịch sử hội thoại, ngữ cảnh tìm kiếm web & tài liệu đính kèm
# - Hỗ trợ nhiều API key Gemini qua GEMINI_API_KEY / GEMINI_API_KEY_2 / GEMINI_API_KEYS
# - Tự động chuyển model dự phòng; retry lỗi tạm thời; tạm "nghỉ" model hay lỗi
# - API key: CHỈ đọc từ env / .env / st.secrets (không có key mặc định trong code)
# ------------------------------------------------------------

from collections import OrderedDict
import json
import logging
import os
import re
import time
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Dict, Iterator, List, Tuple

try:
    import httpx
    HAS_HTTPX = True
except ImportError:
    httpx = None  # type: ignore
    HAS_HTTPX = False

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logging.getLogger("httpx").setLevel(logging.WARNING)
logging.getLogger("httpcore").setLevel(logging.WARNING)
log = logging.getLogger("brain")

if not HAS_HTTPX:
    log.warning("Chưa cài httpx -> chữ sẽ hiện một lần thay vì chạy dần. Chạy: pip install httpx")

try:  # nạp file .env ở thư mục gốc dự án (ưu tiên biến môi trường / st.secrets có sẵn)
    from dotenv import load_dotenv

    _ENV_PATH = Path(__file__).resolve().parent.parent / ".env"
    load_dotenv(dotenv_path=_ENV_PATH, override=False)
except ImportError:
    pass

try:  # bộ đọc tài liệu là tùy chọn: thiếu file/thư viện thì brain vẫn chạy
    from modules.doc_reader import extract_text_from_uploaded_file
except Exception as _exc:  # noqa: BLE001
    extract_text_from_uploaded_file = None  # type: ignore[assignment]
    log.warning("Không nạp được modules.doc_reader (%s) - bỏ qua đọc tài liệu", type(_exc).__name__)


def _get_secret(key: str, default: str = "") -> str:
    val = (os.getenv(key) or "").strip()
    if val:
        return val
    try:
        import streamlit as st  # type: ignore

        if hasattr(st, "secrets") and key in st.secrets:
            return str(st.secrets[key]).strip()
    except Exception:
        pass
    return default


def _num(key: str, default, cast=int):
    try:
        return cast(_get_secret(key, str(default)) or default)
    except (TypeError, ValueError):
        return default


def _split_keys(raw: str) -> List[str]:
    if not raw:
        return []
    parts = re.split(r"[\s,;]+", raw.strip())
    return [p.strip() for p in parts if p and p.strip()]


def _get_gemini_keys() -> List[str]:
    """Lấy danh sách API key Gemini theo đúng thứ tự ưu tiên."""
    keys: List[str] = []
    candidate_names = [
        "GEMINI_API_KEY",
        "GEMINI_API_KEY_2",
        "GEMINI_API_KEYS",
    ]
    for name in candidate_names:
        for k in _split_keys(_get_secret(name)):
            if k not in keys:
                keys.append(k)
    return keys


# ----------------------------------------------------------------------
# Cấu hình khóa API & tham số (env / .env / st.secrets)
# ----------------------------------------------------------------------
GROQ_API_KEY = _get_secret("GROQ_API_KEY")
GEMINI_API_KEYS: List[str] = _get_gemini_keys()
GEMINI_API_KEY = GEMINI_API_KEYS[0] if GEMINI_API_KEYS else ""
NVIDIA_API_KEY = _get_secret("NVIDIA_API_KEY")
OPENROUTER_API_KEY = _get_secret("OPENROUTER_API_KEY")
SEARCH_API_KEY = _get_secret("SERPAPI_KEY")

GEMINI_MODEL_1 = _get_secret("GEMINI_MODEL_1", "gemini-3.8-flash")
GROQ_MODEL_1 = _get_secret("GROQ_MODEL_1", "openai/gpt-oss-120b")
GROQ_MODEL_2 = _get_secret("GROQ_MODEL_2", "openai/gpt-oss-20b")
NVIDIA_MODEL_1 = _get_secret("NVIDIA_MODEL_1", "nvidia/nemotron-3.5-lightning-30b-a3b")
NVIDIA_MODEL_2 = _get_secret("NVIDIA_MODEL_2", "google/gemma-4-31b-it")
NVIDIA_MODEL_3 = _get_secret("NVIDIA_MODEL_3", "deepseek-ai/deepseek-v4.1-flash")
OPENROUTER_FREE_AUTO = _get_secret("OPENROUTER_FREE_AUTO", "openrouter/free")
# Tên biến cũ OPENROUTER_VISION_FREE vẫn được đọc để .env cũ không bị lỗi
OPENROUTER_GEMMA_FREE = _get_secret("OPENROUTER_GEMMA_FREE") or _get_secret(
    "OPENROUTER_VISION_FREE", "google/gemma-4-26b-a4b-it:free"
)
OPENROUTER_REASONING_FREE = _get_secret(
    "OPENROUTER_REASONING_FREE", "nvidia/nemotron-3-ultra:free"
)

MAX_HISTORY_TURNS = _num("MAX_HISTORY_TURNS", 12)
MAX_MESSAGE_CHARS = _num("MAX_MESSAGE_CHARS", 4000)
MAX_OUTPUT_TOKENS = _num("MAX_OUTPUT_TOKENS", 4096)
REQUEST_TIMEOUT = _num("LLM_TIMEOUT_SECONDS", 45.0, float)
SEARCH_TIMEOUT = _num("SEARCH_TIMEOUT_SECONDS", 6.0, float)
MAX_DOC_CHARS = _num("MAX_DOC_CHARS", 60000)
WEB_SEARCH_MODE = _get_secret("WEB_SEARCH_MODE", "auto").lower()
# Mặc định để trống -> chạy mức bình thường của model; chỉ gửi khi cấu hình rõ low/medium/high
GROQ_REASONING_EFFORT = _get_secret("GROQ_REASONING_EFFORT", "").lower()

# Chỉ dùng để nhận ra tệp ảnh lỡ bị đính kèm (ảnh không còn được đọc)
_IMAGE_EXTS = (".png", ".jpg", ".jpeg", ".webp", ".gif")
_DOC_BLOCK_HEADER = "Dựa vào nội dung tệp dưới đây để trả lời:\n\n"
_DOC_QUESTION_SEP = "\n\n=== CÂU HỎI ===\n"

# ----------------------------------------------------------------------
# Danh sách model (Gemini mặc định ở đầu, kèm Groq, NVIDIA NIM, OpenRouter)
# ----------------------------------------------------------------------
MODEL_OPTIONS: Dict[str, str] = {
    "Gemini (Flash)": f"gemini:{GEMINI_MODEL_1}",
    "Groq (GPT-OSS 120B)": f"groq:{GROQ_MODEL_1}",
    "Groq (GPT-OSS 20B)": f"groq:{GROQ_MODEL_2}",
    "NVIDIA (Nemotron 3.5 Lightning 30B)": f"nvidia:{NVIDIA_MODEL_1}",
    "NVIDIA (Gemma 4 31B)": f"nvidia:{NVIDIA_MODEL_2}",
    "NVIDIA (DeepSeek V4.1 Flash)": f"nvidia:{NVIDIA_MODEL_3}",
    "OpenRouter (Auto Free)": f"openrouter:{OPENROUTER_FREE_AUTO}",
    "OpenRouter (Gemma 4 26B Free)": f"openrouter:{OPENROUTER_GEMMA_FREE}",
    "OpenRouter (Nemotron Ultra Free)": f"openrouter:{OPENROUTER_REASONING_FREE}",
}

DEFAULT_MODEL = next(iter(MODEL_OPTIONS.values()))

FALLBACK_ORDER: Dict[str, tuple[str, ...]] = {
    f"gemini:{GEMINI_MODEL_1}": (
        f"groq:{GROQ_MODEL_1}",
        f"nvidia:{NVIDIA_MODEL_1}",
        f"openrouter:{OPENROUTER_FREE_AUTO}",
        f"groq:{GROQ_MODEL_2}",
    ),
    f"groq:{GROQ_MODEL_1}": (
        f"gemini:{GEMINI_MODEL_1}",
        f"nvidia:{NVIDIA_MODEL_1}",
        f"openrouter:{OPENROUTER_FREE_AUTO}",
        f"groq:{GROQ_MODEL_2}",
    ),
    f"groq:{GROQ_MODEL_2}": (
        f"groq:{GROQ_MODEL_1}",
        f"gemini:{GEMINI_MODEL_1}",
        f"nvidia:{NVIDIA_MODEL_1}",
        f"openrouter:{OPENROUTER_FREE_AUTO}",
    ),
    f"nvidia:{NVIDIA_MODEL_1}": (
        f"nvidia:{NVIDIA_MODEL_2}",
        f"gemini:{GEMINI_MODEL_1}",
        f"groq:{GROQ_MODEL_1}",
        f"openrouter:{OPENROUTER_FREE_AUTO}",
    ),
    f"nvidia:{NVIDIA_MODEL_2}": (
        f"nvidia:{NVIDIA_MODEL_1}",
        f"gemini:{GEMINI_MODEL_1}",
        f"groq:{GROQ_MODEL_1}",
        f"openrouter:{OPENROUTER_FREE_AUTO}",
    ),
    f"nvidia:{NVIDIA_MODEL_3}": (
        f"nvidia:{NVIDIA_MODEL_1}",
        f"gemini:{GEMINI_MODEL_1}",
        f"groq:{GROQ_MODEL_1}",
        f"openrouter:{OPENROUTER_FREE_AUTO}",
    ),
    f"openrouter:{OPENROUTER_FREE_AUTO}": (
        f"gemini:{GEMINI_MODEL_1}",
        f"groq:{GROQ_MODEL_1}",
        f"nvidia:{NVIDIA_MODEL_1}",
        f"openrouter:{OPENROUTER_GEMMA_FREE}",
    ),
    f"openrouter:{OPENROUTER_GEMMA_FREE}": (
        f"gemini:{GEMINI_MODEL_1}",
        f"nvidia:{NVIDIA_MODEL_2}",
        f"openrouter:{OPENROUTER_FREE_AUTO}",
        f"groq:{GROQ_MODEL_1}",
    ),
    f"openrouter:{OPENROUTER_REASONING_FREE}": (
        f"gemini:{GEMINI_MODEL_1}",
        f"nvidia:{NVIDIA_MODEL_1}",
        f"openrouter:{OPENROUTER_FREE_AUTO}",
        f"groq:{GROQ_MODEL_1}",
    ),
}


# ----------------------------------------------------------------------
# HTTP dùng chung + fallback urllib nếu chưa cài httpx
# ----------------------------------------------------------------------
_HTTP: Any = None


def _http() -> Any:
    global _HTTP
    if not HAS_HTTPX:
        return None
    if _HTTP is None or _HTTP.is_closed:
        _HTTP = httpx.Client(
            timeout=httpx.Timeout(REQUEST_TIMEOUT, connect=10.0),
            follow_redirects=True,
        )
    return _HTTP


class LLMError(RuntimeError):
    def __init__(self, message: str, status: int | None = None, retry_after: float | None = None):
        super().__init__(message)
        self.status = status
        self.retry_after = retry_after


class _SimpleResponse:
    def __init__(self, status_code: int, body_bytes: bytes, headers: Dict[str, str] | None = None):
        self.status_code = status_code
        self._body = body_bytes
        self.headers = {k.lower(): v for k, v in (headers or {}).items()}

    @property
    def text(self) -> str:
        return self._body.decode("utf-8", errors="replace")

    def read(self) -> bytes:
        return self._body

    def json(self) -> Any:
        return json.loads(self.text)

    def iter_lines(self) -> Iterator[str]:
        for line in self.text.splitlines():
            yield line

    def raise_for_status(self) -> None:
        if self.status_code >= 400:
            raise LLMError(f"HTTP {self.status_code}: {self.text[:250]}", self.status_code)

    def __enter__(self) -> "_SimpleResponse":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        return None


def _post_json(
    url: str,
    headers: Dict[str, str],
    payload: Dict[str, Any],
    params: Dict[str, Any] | None = None,
    stream: bool = False,
) -> Any:
    client = _http()
    if client is not None:
        if stream:
            return client.stream("POST", url, params=params, headers=headers, json=payload)
        return client.post(url, params=params, headers=headers, json=payload)

    full_url = url
    if params:
        sep = "&" if "?" in full_url else "?"
        full_url = f"{full_url}{sep}{urllib.parse.urlencode(params)}"
    req = urllib.request.Request(
        full_url,
        data=json.dumps(payload).encode("utf-8"),
        headers=headers,
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=REQUEST_TIMEOUT) as resp:
            return _SimpleResponse(resp.status, resp.read(), dict(resp.headers))
    except urllib.error.HTTPError as exc:
        raw = exc.read() if hasattr(exc, "read") else b""
        return _SimpleResponse(exc.code, raw, dict(exc.headers or {}))
    except urllib.error.URLError as exc:
        raise LLMError(f"Lỗi kết nối mạng: {exc.reason}") from exc


def _get_json(url: str, params: Dict[str, Any] | None = None, timeout: float = 10.0) -> Any:
    client = _http()
    if client is not None:
        try:
            resp = client.get(url, params=params, timeout=timeout)
            _check(resp, "HTTP GET")
            return resp.json()
        except httpx.RequestError as exc:
            raise LLMError(f"Lỗi kết nối mạng: {exc}") from exc

    full_url = url
    if params:
        sep = "&" if "?" in full_url else "?"
        full_url = f"{full_url}{sep}{urllib.parse.urlencode(params)}"
    req = urllib.request.Request(full_url, method="GET")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8", errors="replace"))
    except urllib.error.HTTPError as exc:
        raw = exc.read() if hasattr(exc, "read") else b""
        _check(_SimpleResponse(exc.code, raw, dict(exc.headers or {})), "HTTP GET")
    except urllib.error.URLError as exc:
        raise LLMError(f"Lỗi kết nối mạng: {exc.reason}") from exc


def _check(resp: Any, label: str) -> None:
    if resp.status_code < 400:
        return
    if hasattr(resp, "read"):
        resp.read()
    try:
        retry_after = float((resp.headers or {}).get("retry-after", ""))
    except ValueError:
        retry_after = None
    raise LLMError(f"{label} HTTP {resp.status_code}: {resp.text[:250]}", resp.status_code, retry_after)


def _sse_json(resp: Any) -> Iterator[Dict[str, Any]]:
    """Đọc luồng SSE, trả về từng chunk JSON (lỗi giữa luồng -> LLMError)."""
    for line in resp.iter_lines():
        line = (line or "").strip()
        if not line or line.startswith(":"):
            continue
        if line.startswith("data:"):
            line = line[5:].strip()
        if line == "[DONE]":
            return
        try:
            obj = json.loads(line)
        except ValueError:
            log.debug("Bỏ qua dòng SSE không hợp lệ")
            continue
        if not isinstance(obj, dict):
            continue
        err = obj.get("error")
        if err:
            code = err.get("code") if isinstance(err, dict) else None
            msg = err.get("message") if isinstance(err, dict) else err
            raise LLMError(f"Lỗi trong luồng phản hồi: {str(msg)[:250]}", code if isinstance(code, int) else None)
        yield obj


# ----------------------------------------------------------------------
# Helper – Ghép system instruction
# ----------------------------------------------------------------------
_STYLE_MARK = "Phong cách phản hồi:"
_SEARCH_HEADER = "Dữ liệu tham khảo mới nhất từ Internet:"


def build_system_instruction(
    base_instruction: str = "",
    long_term_memory: str = "",
    search_context: str = "",
) -> str:
    parts: List[str] = []
    base = (base_instruction or "").strip()
    if base:
        parts.append(base)
    if long_term_memory and long_term_memory.strip():
        parts.append(
            "Quy tắc & sở thích dài hạn của người dùng (luôn ưu tiên tuân thủ):\n"
            f"{long_term_memory.strip()}"
        )
    if search_context and search_context.strip():
        parts.append(
            f"{_SEARCH_HEADER}\n"
            f"{search_context.strip()}\n"
            "Nguyên tắc: Chỉ dùng thông tin tìm kiếm ở trên cho các sự kiện, số liệu hoặc thông tin cập nhật; "
            "nếu không đủ dữ liệu để khẳng định, hãy nói rõ là chưa đủ thông tin, tuyệt đối không tự đoán."
        )
    if _STYLE_MARK not in base:
        parts.append(
            f"{_STYLE_MARK} Tự nhiên, rõ ràng, mạch lạc, đủ ý, trả lời thẳng vào trọng tâm bằng tiếng Việt "
            "(trừ khi người dùng yêu cầu ngôn ngữ khác). Không mở đầu sáo rỗng, không ngắt câu dở dang."
        )
        parts.append(f"Ngày hiện tại: {datetime.now():%d/%m/%Y}.")
    return "\n\n".join(parts)


# ----------------------------------------------------------------------
# Helper – Web search (SerpAPI, tùy chọn) + cache LRU
# ----------------------------------------------------------------------
_SEARCH_CACHE: "OrderedDict[str, Tuple[float, str]]" = OrderedDict()
_SEARCH_CACHE_MAX = 64
_SEARCH_TTL = 600.0
_WEB_RE = re.compile(
    r"hôm nay|hiện (?:nay|tại|giờ)|mới nhất|gần đây|tin tức|tin mới|tỷ giá|tỉ giá|giá cước|giá cả"
    r"|giá bao nhiêu|giá vàng|giá xăng|thời tiết|năm nay|tuần này|tháng này|ngày mai|cập nhật"
    r"|thông tư|nghị định|quy định mới|chính sách mới|\b20\d{2}\b|latest|today|news|price|current",
    re.IGNORECASE,
)


def _needs_web(prompt: str) -> bool:
    mode = _get_secret("WEB_SEARCH_MODE", WEB_SEARCH_MODE).lower()
    if mode == "off":
        return False
    if mode == "always":
        return True
    return len(prompt) <= 400 and bool(_WEB_RE.search(prompt))


needs_web = _needs_web


def web_search(query: str, max_results: int = 3) -> str:
    q = " ".join((query or "").split())[:200]
    api_key = _get_secret("SERPAPI_KEY", SEARCH_API_KEY)
    if not api_key or not q:
        return ""

    key = q.lower()
    cached = _SEARCH_CACHE.get(key)
    if cached and time.monotonic() - cached[0] < _SEARCH_TTL:
        _SEARCH_CACHE.move_to_end(key)
        return cached[1]
    if cached:
        _SEARCH_CACHE.pop(key, None)

    params = {"engine": "google", "q": q, "num": max_results, "api_key": api_key}
    try:
        data = _get_json("https://serpapi.com/search", params=params, timeout=SEARCH_TIMEOUT)
        items = (data or {}).get("organic_results") or []
    except Exception as exc:
        log.warning("Web-search thất bại: %s", type(exc).__name__)
        return ""

    lines = []
    for it in items:
        if isinstance(it, dict) and it.get("snippet"):
            title = it.get("title")
            lines.append(f"- {title}: {it['snippet']}" if title else f"- {it['snippet']}")
    result = "\n".join(lines)

    if len(_SEARCH_CACHE) >= _SEARCH_CACHE_MAX:
        _SEARCH_CACHE.popitem(last=False)
    _SEARCH_CACHE[key] = (time.monotonic(), result)
    return result


_ERROR_PREFIXES = ("Đã xảy ra lỗi", "Chưa cấu hình", "Thiếu ", "Không gọi được", "Tất cả model đã thử")
_ERROR_FRAGMENTS = ("has no attribute", "unhashable type")
_REFUSAL_PREFIXES = (
    "xin lỗi, tôi không thể thực hiện yêu cầu",
    "xin lỗi, tôi không thể giúp bạn",
)


def _is_error_text(text: str) -> bool:
    t = (text or "").strip()
    return (
        t.startswith(_ERROR_PREFIXES)
        or (len(t) <= 300 and any(f in t for f in _ERROR_FRAGMENTS))
        or t.lower().startswith(_REFUSAL_PREFIXES)
    )


def _extract_text_from_content(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "\n".join(
            b.get("text", "")
            for b in content
            if isinstance(b, dict) and b.get("type") == "text" and b.get("text")
        )
    if isinstance(content, dict):
        if isinstance(content.get("text"), str):
            return content["text"]
        if isinstance(content.get("content"), str):
            return content["content"]
    return str(content or "")


def _split_attached_docs(raw_prompt: str) -> Tuple[str, str]:
    """Tách riêng nội dung tệp đính kèm khỏi câu hỏi để đưa vào khối system."""
    text = (raw_prompt or "").strip()
    if text.startswith(_DOC_BLOCK_HEADER) and _DOC_QUESTION_SEP in text:
        doc_part, _, question_part = text[len(_DOC_BLOCK_HEADER):].partition(_DOC_QUESTION_SEP)
        return question_part.strip() or "Hãy tóm tắt nội dung chính.", doc_part.strip()
    return text, ""


# ----------------------------------------------------------------------
# Helper – Ghép prompt (chỉ văn bản)
# ----------------------------------------------------------------------
def build_prompt(
    user_prompt: str,
    history: List[Dict[str, Any]] | None,
    system_instruction: str = "",
    web_context: str = "",
) -> List[Dict[str, Any]]:
    messages: List[Dict[str, Any]] = []

    if system_instruction and system_instruction.strip():
        messages.append({"role": "system", "content": system_instruction.strip()})

    cleaned_turns: List[Dict[str, Any]] = []
    for turn in (history or [])[-MAX_HISTORY_TURNS:]:
        if not isinstance(turn, dict):
            continue
        role = turn.get("role", "user")
        if role not in ("user", "assistant", "system"):
            role = "assistant" if role == "model" else "user"
        content = _extract_text_from_content(turn.get("content")).strip()
        if not content or _is_error_text(content):
            continue
        content = content[:MAX_MESSAGE_CHARS]
        if cleaned_turns and cleaned_turns[-1]["role"] == role:
            cleaned_turns[-1]["content"] += "\n\n" + content
        else:
            cleaned_turns.append({"role": role, "content": content})
    while cleaned_turns and cleaned_turns[0]["role"] != "user":
        cleaned_turns.pop(0)
    messages.extend(cleaned_turns)

    if web_context and web_context.strip():
        messages.append({"role": "system", "content": f"Web search context:\n{web_context.strip()}"})

    clean_question, doc_context = _split_attached_docs(user_prompt)
    if doc_context:
        messages.append(
            {
                "role": "system",
                "content": (
                    "Tài liệu tham khảo do người dùng đính kèm "
                    "(hãy dựa vào nội dung này để trả lời câu hỏi kế tiếp):\n\n"
                    f"{doc_context}"
                ),
            }
        )

    messages.append({"role": "user", "content": clean_question})
    return messages


# ----------------------------------------------------------------------
# Clients
# ----------------------------------------------------------------------
class BaseModelClient:
    provider = "base"
    LABEL = "Base"
    DEFAULT_MODEL = ""

    def __init__(self, model: str | None = None, temperature: float = 0.7, api_key: str | None = None):
        self.model = model or self.DEFAULT_MODEL
        self.temperature = temperature
        self._override_key = (api_key or "").strip() if api_key is not None else None
        self.name = self.provider

    def _api_key(self) -> str:
        raise NotImplementedError

    def _require_key(self) -> str:
        key = self._override_key if self._override_key is not None else self._api_key()
        if not key:
            raise LLMError(f"{self.provider.upper()}_API_KEY chưa được thiết lập.")
        return key

    def _build_payload(self, messages: List[Dict[str, Any]], stream: bool) -> Dict[str, Any]:
        raise NotImplementedError

    def _stream_text(self, payload: Dict[str, Any]) -> Iterator[str]:
        raise NotImplementedError

    def _generate_text(self, payload: Dict[str, Any]) -> str:
        raise NotImplementedError

    def stream(self, messages: List[Dict[str, Any]]) -> Iterator[str]:
        return self._stream_text(self._build_payload(messages, stream=True))

    def generate(self, messages: List[Dict[str, Any]]) -> str:
        return self._generate_text(self._build_payload(messages, stream=False))


class _OpenAICompatClient(BaseModelClient):
    """Dùng chung cho Groq, NVIDIA NIM và OpenRouter (chuẩn OpenAI chat/completions)."""

    ENDPOINT = ""

    def _headers(self) -> Dict[str, str]:
        return {"Authorization": f"Bearer {self._require_key()}", "Content-Type": "application/json"}

    def _extra_payload(self) -> Dict[str, Any]:
        return {}

    def _build_payload(self, messages: List[Dict[str, Any]], stream: bool) -> Dict[str, Any]:
        system_texts: List[str] = []
        rest: List[Dict[str, Any]] = []
        for m in messages:
            if m.get("role") == "system":
                text = _extract_text_from_content(m.get("content")).strip()
                if text:
                    system_texts.append(text)
            else:
                rest.append(m)
        final_messages = (
            [{"role": "system", "content": "\n\n".join(system_texts)}] if system_texts else []
        ) + rest
        payload: Dict[str, Any] = {
            "model": self.model,
            "messages": final_messages,
            "temperature": self.temperature,
            "max_tokens": MAX_OUTPUT_TOKENS,
            "stream": stream,
        }
        payload.update(self._extra_payload())
        return payload

    def _stream_text(self, payload: Dict[str, Any]) -> Iterator[str]:
        headers = self._headers()
        with _post_json(self.ENDPOINT, headers=headers, payload=payload, stream=True) as resp:
            _check(resp, self.LABEL)
            for chunk in _sse_json(resp):
                choices = chunk.get("choices") or []
                first = choices[0] if choices and isinstance(choices[0], dict) else {}
                text = (first.get("delta") or {}).get("content")
                if isinstance(text, str) and text:
                    yield text

    def _generate_text(self, payload: Dict[str, Any]) -> str:
        resp = _post_json(self.ENDPOINT, headers=self._headers(), payload=payload, stream=False)
        _check(resp, self.LABEL)
        choices = (resp.json() or {}).get("choices") or []
        if not choices or not isinstance(choices[0], dict):
            return ""
        return str((choices[0].get("message") or {}).get("content") or "")


class GroqClient(_OpenAICompatClient):
    provider, LABEL, DEFAULT_MODEL = "groq", "Groq", GROQ_MODEL_1
    ENDPOINT = "https://api.groq.com/openai/v1/chat/completions"

    def _api_key(self) -> str:
        return _get_secret("GROQ_API_KEY", GROQ_API_KEY)

    def _extra_payload(self) -> Dict[str, Any]:
        effort = _get_secret("GROQ_REASONING_EFFORT", GROQ_REASONING_EFFORT).lower()
        if effort in ("low", "medium", "high") and "gpt-oss" in self.model.lower():
            return {"reasoning_effort": effort}
        return {}


class NvidiaClient(_OpenAICompatClient):
    provider, LABEL, DEFAULT_MODEL = "nvidia", "NVIDIA NIM", NVIDIA_MODEL_1
    ENDPOINT = "https://integrate.api.nvidia.com/v1/chat/completions"

    def _api_key(self) -> str:
        return _get_secret("NVIDIA_API_KEY", NVIDIA_API_KEY)


class OpenRouterClient(_OpenAICompatClient):
    provider, LABEL, DEFAULT_MODEL = "openrouter", "OpenRouter", OPENROUTER_FREE_AUTO
    ENDPOINT = "https://openrouter.ai/api/v1/chat/completions"

    def _api_key(self) -> str:
        return _get_secret("OPENROUTER_API_KEY", OPENROUTER_API_KEY)

    def _headers(self) -> Dict[str, str]:
        return {
            **super()._headers(),
            "HTTP-Referer": _get_secret("OPENROUTER_REFERER", "http://localhost:8501"),
            "X-Title": "VTUS AI",
        }


def _gemini_parts(content: Any) -> List[Dict[str, Any]]:
    text = _extract_text_from_content(content).strip()
    return [{"text": text}] if text else []


class GeminiClient(BaseModelClient):
    provider, LABEL, DEFAULT_MODEL = "gemini", "Gemini", GEMINI_MODEL_1
    BASE = "https://generativelanguage.googleapis.com/v1beta/models/{model}:"
    STREAM_ENDPOINT = BASE + "streamGenerateContent"
    GENERATE_ENDPOINT = BASE + "generateContent"

    def _api_key(self) -> str:
        keys = _get_gemini_keys() or GEMINI_API_KEYS
        return keys[0] if keys else GEMINI_API_KEY

    def _headers(self) -> Dict[str, str]:
        return {"x-goog-api-key": self._require_key(), "Content-Type": "application/json"}

    def _build_payload(self, messages: List[Dict[str, Any]], stream: bool) -> Dict[str, Any]:
        system_parts: List[Dict[str, str]] = []
        contents: List[Dict[str, Any]] = []
        for m in messages:
            role, content = m.get("role", "user"), m.get("content", "")
            if not content:
                continue
            if role == "system":
                text = _extract_text_from_content(content)
                if text:
                    system_parts.append({"text": text})
                continue
            parts = _gemini_parts(content)
            if parts:
                contents.append(
                    {"role": "model" if role in ("assistant", "model") else "user", "parts": parts}
                )

        payload: Dict[str, Any] = {
            "contents": contents,
            "generationConfig": {
                "temperature": self.temperature,
                "maxOutputTokens": MAX_OUTPUT_TOKENS,
                "responseMimeType": "text/plain",
            },
        }
        if system_parts:
            payload["systemInstruction"] = {"parts": system_parts}
        return payload

    @staticmethod
    def _parts_text(data: Dict[str, Any]) -> str:
        cands = (data or {}).get("candidates") or []
        if not cands or not isinstance(cands[0], dict):
            return ""
        parts = (cands[0].get("content") or {}).get("parts") or []
        return "".join(
            p.get("text", "") for p in parts if isinstance(p, dict) and not p.get("thought")
        )

    def _stream_text(self, payload: Dict[str, Any]) -> Iterator[str]:
        url = self.STREAM_ENDPOINT.format(model=self.model)
        headers = self._headers()
        with _post_json(url, headers=headers, payload=payload, params={"alt": "sse"}, stream=True) as resp:
            _check(resp, self.LABEL)
            for chunk in _sse_json(resp):
                text = self._parts_text(chunk)
                if text:
                    yield text

    def _generate_text(self, payload: Dict[str, Any]) -> str:
        url = self.GENERATE_ENDPOINT.format(model=self.model)
        resp = _post_json(url, headers=self._headers(), payload=payload, stream=False)
        _check(resp, self.LABEL)
        return self._parts_text(resp.json() or {})


_PROVIDERS: Dict[str, Tuple[type, str]] = {
    "gemini": (GeminiClient, GEMINI_MODEL_1),
    "groq": (GroqClient, GROQ_MODEL_1),
    "nvidia": (NvidiaClient, NVIDIA_MODEL_1),
    "openrouter": (OpenRouterClient, OPENROUTER_FREE_AUTO),
}
_KEYS = {
    "gemini": lambda: bool(_get_gemini_keys() or GEMINI_API_KEYS or _get_secret("GEMINI_API_KEY", GEMINI_API_KEY)),
    "groq": lambda: bool(_get_secret("GROQ_API_KEY", GROQ_API_KEY)),
    "nvidia": lambda: bool(_get_secret("NVIDIA_API_KEY", NVIDIA_API_KEY)),
    "openrouter": lambda: bool(_get_secret("OPENROUTER_API_KEY", OPENROUTER_API_KEY)),
}


# ----------------------------------------------------------------------
# Phân giải model, danh sách dự phòng, cooldown
# ----------------------------------------------------------------------
def _normalize_model_target(model_name: str | None) -> str:
    raw = (model_name or "").strip()
    if not raw:
        return DEFAULT_MODEL
    if raw in MODEL_OPTIONS:
        return MODEL_OPTIONS[raw]
    if raw.split(":", 1)[0] in _PROVIDERS and ":" in raw:
        return raw
    raw = raw.removeprefix("models/")
    if raw.startswith("gemini"):
        return f"gemini:{raw}"
    if raw.endswith(":free"):
        return f"openrouter:{raw}"
    if raw.startswith(("nvidia/", "deepseek-ai/", "moonshotai/", "google/gemma-4-31b")):
        return f"nvidia:{raw}"
    if "/" in raw:
        return f"openrouter:{raw}"
    return f"groq:{raw}"


def _build_client_for_target(
    target: str, temperature: float, api_key: str | None = None
) -> BaseModelClient:
    normalized = _normalize_model_target(target)
    provider, _, model_id = normalized.partition(":")
    if provider not in _PROVIDERS:
        return GroqClient(model=normalized, temperature=temperature, api_key=api_key)
    cls, default_model = _PROVIDERS[provider]
    return cls(model=model_id.strip() or default_model, temperature=temperature, api_key=api_key)


def _has_key(target: str) -> bool:
    getter = _KEYS.get(target.split(":", 1)[0])
    return bool(getter and getter())


def model_has_key(model_name: str | None) -> bool:
    """Công khai cho app.py: model được chọn đã có API key chưa?"""
    return _has_key(_normalize_model_target(model_name))


_COOLDOWN: Dict[str, float] = {}


def _cool(target: str, seconds: float) -> None:
    _COOLDOWN[target] = time.monotonic() + seconds


def _is_cooling(target: str) -> bool:
    return _COOLDOWN.get(target, 0.0) > time.monotonic()


def _get_candidate_targets(model_name: str | None) -> List[str]:
    primary = _normalize_model_target(model_name)
    pool = [primary, *FALLBACK_ORDER.get(primary, ()), *MODEL_OPTIONS.values()]
    ordered = list(dict.fromkeys(pool))
    return [t for t in ordered if not _is_cooling(t)] + [t for t in ordered if _is_cooling(t)]


def _iter_target_invocations(
    candidates: List[str], temperature: float
) -> Iterator[Tuple[str, BaseModelClient]]:
    for target in candidates:
        provider = target.split(":", 1)[0]
        if provider == "gemini":
            gemini_keys = _get_gemini_keys() or GEMINI_API_KEYS
            for k in gemini_keys:
                yield target, _build_client_for_target(target, temperature, api_key=k)
        elif _has_key(target):
            yield target, _build_client_for_target(target, temperature)


def build_enriched_prompt(user_prompt: str, uploaded_file=None) -> tuple[str, str | None]:
    """Gắn nội dung tài liệu cục bộ (Word/PDF/CSV/XLSX/TXT) vào prompt người dùng."""
    q = (user_prompt or "").strip() or "Hãy tóm tắt nội dung chính."
    if uploaded_file is None:
        return q, None
    files = list(uploaded_file) if isinstance(uploaded_file, (list, tuple)) else [uploaded_file]
    files = [f for f in files if f is not None]
    if not files:
        return q, None

    notes: List[str] = []
    errors: List[str] = []
    blocks: List[str] = []
    budget = MAX_DOC_CHARS

    for f in files:
        name = getattr(f, "name", "") or "tệp"
        if name.lower().endswith(_IMAGE_EXTS):
            notes.append(f"Đã bỏ qua ảnh {name} (VTUS AI không còn đọc hình ảnh)")
            continue
        if extract_text_from_uploaded_file is None:
            errors.append(f"Chưa có bộ đọc tài liệu để đọc {name}")
            continue
        try:
            res = extract_text_from_uploaded_file(f)
        except Exception as exc:  # noqa: BLE001
            errors.append(f"Không đọc được {name} ({type(exc).__name__})")
            continue
        if not isinstance(res, dict) or not res.get("ok"):
            err = res.get("error") if isinstance(res, dict) else None
            errors.append(str(err or f"Không đọc được {name}"))
            continue

        text = str(res.get("text") or "")
        if budget <= 0:
            notes.append(f"Bỏ qua {name} (vượt giới hạn {MAX_DOC_CHARS:,} ký tự)")
            continue
        if len(text) > budget:
            text = text[:budget] + "\n[...đã cắt bớt phần còn lại...]"
            notes.append(f"Đã đọc tệp: {name} (đã cắt bớt, giới hạn {MAX_DOC_CHARS:,} ký tự)")
        else:
            notes.append(f"Đã đọc tệp: {name}")
        budget -= len(text)
        blocks.append(f"=== {name} ===\n{text}")

    note = "; ".join(notes + errors) or None
    if not blocks:
        if errors:
            return f"{q}\n\n[Lỗi tệp: {'; '.join(errors)}]", note
        return q, note

    prompt = (
        f"{_DOC_BLOCK_HEADER}"
        + "\n\n".join(blocks)
        + f"{_DOC_QUESTION_SEP}{q}"
    )
    return prompt, note


def _prepare_messages(
    prompt: str,
    history: List[Dict[str, Any]] | None,
    system_instruction: str,
) -> List[Dict[str, Any]]:
    system_instruction = system_instruction or ""
    question_only, _ = _split_attached_docs(prompt)

    # app.py đã dựng sẵn system prompt (kèm kết quả tìm web nếu có) -> KHÔNG tìm web lần nữa
    if _STYLE_MARK in system_instruction:
        return build_prompt(
            user_prompt=prompt,
            history=history or [],
            system_instruction=system_instruction,
        )

    web_ctx = ""
    if _SEARCH_HEADER not in system_instruction and question_only.strip() and _needs_web(question_only):
        web_ctx = web_search(question_only)
    return build_prompt(
        user_prompt=prompt,
        history=history or [],
        system_instruction=build_system_instruction(
            base_instruction=system_instruction, search_context=web_ctx
        ),
    )


# ----------------------------------------------------------------------
# Vòng chuyển model dự phòng dùng chung cho stream & generate
# ----------------------------------------------------------------------
def _is_transport_err(exc: Exception) -> bool:
    if isinstance(exc, (TimeoutError, ConnectionError, OSError, urllib.error.URLError)):
        return True
    if HAS_HTTPX and httpx is not None and isinstance(exc, httpx.TransportError):
        return True
    return False


def _failure_policy(exc: Exception) -> Tuple[bool, float]:
    """Trả về (có nên thử lại cùng model không, số giây cho model 'nghỉ')."""
    status = getattr(exc, "status", None)
    if status is None and HAS_HTTPX and httpx is not None and isinstance(exc, httpx.HTTPStatusError):
        status = exc.response.status_code
    if status == 429:
        return False, min(getattr(exc, "retry_after", None) or 60.0, 300.0)
    if status in (401, 402, 403, 404):
        return False, 600.0
    if (isinstance(status, int) and (status >= 500 or status == 408)) or _is_transport_err(exc):
        return True, 30.0
    return False, 0.0


def _describe(exc: Exception | None) -> str:
    return (str(exc) or type(exc).__name__) if exc else "không rõ"


def _ensure_any_key(candidates: List[str]) -> None:
    if not any(_has_key(t) for t in candidates):
        raise RuntimeError(
            "Chưa cấu hình API key nào (GEMINI_API_KEY / GROQ_API_KEY / NVIDIA_API_KEY / OPENROUTER_API_KEY)."
        )


def _failover_stream(
    candidates: List[str],
    temperature: float,
    call: Callable[[BaseModelClient], Iterator[str]],
) -> Iterator[str]:
    _ensure_any_key(candidates)
    last_exc: Exception | None = None
    tried: List[str] = []
    for target, client in _iter_target_invocations(candidates, temperature):
        tried.append(target)
        for attempt in (1, 2):
            emitted = False
            try:
                for chunk in call(client):
                    if chunk:
                        emitted = True
                        yield chunk
                if emitted:
                    return
                raise LLMError("Mô hình không trả về nội dung văn bản.")
            except Exception as exc:
                if emitted:
                    raise
                last_exc = exc
                retry, cooldown = _failure_policy(exc)
                log.warning("Model %s lỗi (lần %d): %s", target, attempt, _describe(exc))
                if retry and attempt == 1:
                    time.sleep(0.5)
                    continue
                if cooldown:
                    _cool(target, cooldown)
                break

    raise RuntimeError(
        f"Tất cả model đã thử ({', '.join(dict.fromkeys(tried))}) đều lỗi: {_describe(last_exc)}"
    )


def _failover_generate(
    candidates: List[str],
    temperature: float,
    call: Callable[[BaseModelClient], str],
) -> str:
    _ensure_any_key(candidates)
    last_exc: Exception | None = None
    tried: List[str] = []
    for target, client in _iter_target_invocations(candidates, temperature):
        tried.append(target)
        for attempt in (1, 2):
            try:
                text = (call(client) or "").strip()
                if text:
                    return text
                raise LLMError("Mô hình không trả về nội dung văn bản.")
            except Exception as exc:
                last_exc = exc
                retry, cooldown = _failure_policy(exc)
                log.warning("Model %s lỗi (lần %d): %s", target, attempt, _describe(exc))
                if retry and attempt == 1:
                    time.sleep(0.5)
                    continue
                if cooldown:
                    _cool(target, cooldown)
                break

    raise RuntimeError(
        f"Tất cả model đã thử ({', '.join(dict.fromkeys(tried))}) đều lỗi: {_describe(last_exc)}"
    )


# ----------------------------------------------------------------------
# Public functions
# ----------------------------------------------------------------------
_EMPTY_MSG = "Bạn chưa nhập nội dung câu hỏi."


def stream_reply(
    prompt: str,
    history: List[Dict[str, Any]] | None = None,
    model_name: str = DEFAULT_MODEL,
    system_instruction: str = "",
    temperature: float = 0.7,
) -> Iterator[str]:
    cleaned = (prompt or "").strip()
    if not cleaned:
        yield _EMPTY_MSG
        return

    messages = _prepare_messages(cleaned, history, system_instruction)
    candidates = _get_candidate_targets(model_name)
    yield from _failover_stream(candidates, temperature, lambda c: c.stream(messages))


def generate_reply(
    prompt: str,
    history: List[Dict[str, Any]] | None = None,
    model_name: str = DEFAULT_MODEL,
    system_instruction: str = "",
    temperature: float = 0.7,
) -> str:
    cleaned = (prompt or "").strip()
    if not cleaned:
        return _EMPTY_MSG

    messages = _prepare_messages(cleaned, history, system_instruction)
    candidates = _get_candidate_targets(model_name)
    return _failover_generate(candidates, temperature, lambda c: c.generate(messages))
